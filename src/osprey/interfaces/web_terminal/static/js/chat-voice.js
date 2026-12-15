// @ts-check
/**
 * OSPREY Web Terminal — Simple-mode operator chat: voice input.
 *
 * One mic icon beside Send. How the operator talks through it is the
 * deployment's choice, `web.voice.inputs` in its config, which the server
 * settles and sends with GET /api/speech/status: a list of the ways of
 * talking that are switched on, each acting only on its own input. An empty
 * list is no voice input, and the icon is hidden.
 *
 *   button  click and hold the icon (or Space/Enter while it has focus),
 *           speak, release.
 *   key     hold the keyboard chord `web.voice.key` anywhere on the Simple
 *           view, speak, release. Ignored while `mic` is listening, while
 *           focus is in another input, and while a dialog or the palette is
 *           open. A chord the page cannot use (chat-voice-shortcut.js) turns
 *           this input off, with a notice.
 *   mic     click the icon to turn listening on or off, for a push-to-talk
 *           microphone whose own button only lets sound through while held:
 *           speech starts a clip and the quiet after it ends one
 *           (chat-voice-listen.js). Listening turns itself off after five
 *           minutes without speech, when the page is hidden, when the chat
 *           leaves the screen, when the microphone goes away, and after
 *           three clips in a row that ran to the longest length (a loud room,
 *           not speech). With `button` listed too, the icon is `mic`'s.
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
 * minute. The icon is shown only when the server says voice input can work
 * there. Browsers allow the microphone only on secure pages (https, or
 * localhost), and ask the operator's permission the first time.
 *
 * @module chat-voice
 */

import { isTerminalSurface, onSurfaceChange } from './agent-surface.js';
import { fetchSpeechStatus, transcribeSpeech } from './chat-client.js';
import { emitChat, postChatNotice } from './chat-events.js';
import { chatIcon } from './chat-icons.js';
import { createListener } from './chat-voice-listen.js';
import { createHoldRecorder } from './chat-voice-record.js';
import { parseShortcut, matchesShortcut, releasesShortcut } from './chat-voice-shortcut.js';
import { isFeedbackModalOpen } from './feedback-modal.js';
import { isOpen as isPaletteOpen } from './palette.js';

/** Listening (`mic`) turns itself off after this long without speech. */
export const LISTEN_IDLE_MS = 5 * 60_000;
/** Clips waiting for the server beyond this many are dropped, with a notice. */
export const MAX_PENDING_CLIPS = 3;
/** Listening turns itself off after this many full-length clips in a row. */
export const MAX_FULL_CLIPS = 3;

/** The ways of talking this page implements; the server's list is kept to them. */
export const VOICE_INPUTS = Object.freeze(['button', 'key', 'mic']);
/** @typedef {'button' | 'key' | 'mic'} VoiceInputKind */

const IDLE_PLACEHOLDER = 'Message the agent…';
const LISTEN_PLACEHOLDER = 'Listening: hold your mic’s button and speak';

/**
 * Whether *el* takes typed text: an input, a text area, a select or an
 * editable region. Realm-safe (a panel's elements belong to its window), so
 * no `instanceof`.
 * @param {Element | null} el
 * @returns {boolean}
 */
function isEditable(el) {
  if (!el || el.nodeType !== 1) return false;
  if (/** @type {HTMLElement} */ (el).isContentEditable) return true;
  const tag = el.tagName;
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT';
}

/**
 * Insert *text* into *textarea* at its cursor (in place of a selection), with
 * a space either side where it would otherwise run into a word, and leave the
 * cursor after it. Focus moves to the box unless another input has it. The
 * browser's own insert command is used where it works, so the operator can
 * undo the insertion; otherwise the value is edited and an `input` event is
 * sent, as chat.js listens for when resizing the box.
 * @param {HTMLTextAreaElement} textarea
 * @param {string} text
 */
export function insertAtCursor(textarea, text) {
  const { value } = textarea;
  const start = textarea.selectionStart ?? value.length;
  const end = textarea.selectionEnd ?? value.length;
  const before = value.slice(0, start);
  const after = value.slice(end);
  const lead = before && !/\s$/.test(before) ? ' ' : '';
  const trail = after && !/^\s/.test(after) ? ' ' : '';
  const insert = `${lead}${text}${trail}`;
  const active = document.activeElement;
  if (active === textarea || !isEditable(active)) textarea.focus();
  const expected = `${before}${insert}${after}`;
  let done = false;
  if (document.activeElement === textarea && typeof document.execCommand === 'function') {
    textarea.setSelectionRange(start, end);
    try {
      done = document.execCommand('insertText', false, insert) && textarea.value === expected;
    } catch {
      done = false;
    }
  }
  if (!done) {
    textarea.setRangeText(insert, start, end, 'end');
    textarea.dispatchEvent(new Event('input', { bubbles: true }));
  }
  const cursor = before.length + insert.length;
  textarea.setSelectionRange(cursor, cursor);
}

/**
 * Whether a layer that owns the keyboard is in front: the feedback modal, the
 * command palette, or any dialog (a confirm, the tour).
 * @returns {boolean}
 */
function layerOpen() {
  return (
    isFeedbackModalOpen() || isPaletteOpen() || document.querySelector('[role="dialog"]') !== null
  );
}

/**
 * @typedef {object} VoiceInputOptions
 * @property {HTMLTextAreaElement} textarea - where transcripts go
 * @property {HTMLElement} [container] - the chat's root: the talk key is
 *   left alone while focus is in an input outside it
 * @property {(message: string) => void} [onError] - shows a problem to the operator
 * @property {(text: string) => void} [announce] - says a change of state for
 *   a screen reader
 * @property {(constraints?: MediaTrackConstraints) => Promise<MediaStream>} [getMicrophone]
 *   - opens the microphone
 * @property {any} [Recorder] - the MediaRecorder constructor
 * @property {any} [AudioContextImpl] - the AudioContext constructor (`mic`)
 * @property {() => boolean} [isActive] - whether the chat is showing, so the
 *   talk key acts and listening goes on (it is ignored while another view is
 *   in front)
 */

/**
 * @typedef {object} VoiceInput
 * @property {HTMLButtonElement} button - the mic icon, hidden until available
 * @property {() => Promise<boolean>} checkAvailability - ask the server; sets
 *   the inputs and shows the icon when voice input can work here
 * @property {() => VoiceInputKind[]} inputs - the inputs switched on
 * @property {(disabled: boolean) => void} setDisabled - follow the message
 *   box's locked state (a hand-off in progress)
 * @property {() => void} cancel - stop and discard any recording
 * @property {() => void} dispose - stop recording and listening, and drop the
 *   page-wide listeners
 */

/**
 * Create the mic icon for the chat's input box.
 * @param {VoiceInputOptions} options
 * @returns {VoiceInput}
 */
export function createVoiceInput(options) {
  const { textarea, container } = options;
  const onError = options.onError ?? (() => {});
  const announce = options.announce ?? (() => {});
  const getMicrophone =
    options.getMicrophone ??
    ((constraints) => navigator.mediaDevices.getUserMedia({ audio: constraints ?? true }));
  const Recorder = options.Recorder ?? globalThis.MediaRecorder;
  const AudioContextImpl = options.AudioContextImpl ?? globalThis.AudioContext;
  const isActive = options.isActive ?? (() => true);

  /** @type {Set<VoiceInputKind>} */
  let inputs = new Set();
  /** @type {import('./chat-voice-shortcut.js').Shortcut | null} */
  let shortcut = null;
  /** Whether the message box is locked; voice waits with it. */
  let locked = false;
  let disposed = false;

  const button = /** @type {HTMLButtonElement} */ (document.createElement('button'));
  button.type = 'button';
  button.className = 'op-mic-btn';
  button.append(chatIcon('mic'));
  button.hidden = true;

  // The box's own hint, kept: voice only adds how to talk to it.
  const basePlaceholder = textarea.placeholder || IDLE_PLACEHOLDER;
  let idlePlaceholder = basePlaceholder;

  /** The icon is held with `button` only when `mic` does not own it. */
  const holdsIcon = () => inputs.has('button') && !inputs.has('mic');

  // ---- Transcription, one clip at a time in the order spoken ---- //

  let queue = Promise.resolve();
  let pendingClips = 0;

  /**
   * Transcribe a clip and put the text in the input box, or say why there is
   * none.
   * @param {Blob} clip
   */
  async function deliver(clip) {
    try {
      const text = (await transcribeSpeech(clip)).trim();
      if (!text) {
        onError('No speech was recognised. Try again, closer to the microphone.');
        return;
      }
      insertAtCursor(textarea, text);
      announce(`Transcribed: ${text}`);
    } catch (err) {
      onError(/** @type {Error} */ (err).message || 'The recording could not be transcribed.');
    }
  }

  /** @param {Blob} clip */
  function enqueue(clip) {
    if (pendingClips >= MAX_PENDING_CLIPS) {
      onError('Too many clips are waiting to be transcribed; the last one was dropped.');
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

  /** What started the hold in progress: the icon or the talk key. */
  /** @type {'button' | 'key'} */
  let heldBy = 'button';
  const recorder = createHoldRecorder({
    getMicrophone: () => getMicrophone(),
    Recorder,
    onClip: enqueue,
    onTooShort: () =>
      onError(
        heldBy === 'key' && shortcut
          ? `Hold ${shortcut.label} while you speak.`
          : 'Hold the mic button while you speak.'
      ),
    onError,
    onChange: () => {
      render();
      if (recorder.state() === 'recording') announce('Recording');
    },
  });
  const recState = () => recorder.state();

  /** @param {'button' | 'key'} source */
  function start(source) {
    if (recState() !== 'idle' || locked || listenState !== 'off' || !inputs.has(source)) return;
    heldBy = source;
    void recorder.start();
  }
  const stop = () => recorder.stop();
  const cancel = () => recorder.cancel();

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
      onError('Listening turned off after five minutes without speech.');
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
    if (listenState === 'off') return;
    listenState = 'listening';
    render();
    if (!isActive()) {
      stopListening(); // the chat is no longer the view in front
      return;
    }
    fullClips = full ? fullClips + 1 : 0;
    if (fullClips >= MAX_FULL_CLIPS) {
      stopListening();
      onError('Listening turned off: the microphone hears steady sound, not speech.');
      return;
    }
    if (locked) {
      onError('The message box is locked for a moment; that was not transcribed.');
      return;
    }
    enqueue(clip);
  }

  async function startListening() {
    if (listenState !== 'off' || recState() !== 'idle') return;
    listenState = 'starting';
    render();
    try {
      const opened = await createListener({
        getMicrophone,
        AudioContextImpl,
        onStart: () => {
          armIdleTimer();
          listenState = 'hearing';
          render();
        },
        onClip: onListenClip,
        onDrop: () => {
          if (listenState === 'hearing') {
            listenState = 'listening';
            render();
          }
        },
        onEnded: () => {
          stopListening();
          onError('The microphone went away; listening turned off.');
        },
      });
      // Read through a cast: TypeScript cannot see listenState change across the await.
      if (/** @type {string} */ (listenState) !== 'starting' || disposed) {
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
      onError('The microphone could not be opened. Check that this page may use it.');
    }
  }

  // ---- The icon and the box's hint ---- //

  /**
   * Show the state on the icon and in the box's placeholder:
   * `recording`/`hearing` pulse red, `listening` is steady red,
   * `starting`/`transcribing` the accent colour. The icon's role follows the
   * inputs: a listening toggle with `mic`, held with `button`, else only an
   * indicator for the talk key.
   */
  function render() {
    const shown =
      recState() !== 'idle'
        ? recState()
        : listenState !== 'off'
          ? listenState
          : pendingClips > 0
            ? 'transcribing'
            : 'idle';
    button.dataset.state = shown;
    textarea.placeholder =
      recState() === 'starting'
        ? 'Starting the microphone…'
        : recState() === 'recording'
          ? 'Listening… release to finish, Esc to cancel'
          : pendingClips > 0
            ? 'Transcribing…'
            : listenState !== 'off'
              ? LISTEN_PLACEHOLDER
              : idlePlaceholder;
    const role = inputs.has('mic') ? 'toggle' : inputs.has('button') ? 'hold' : 'indicator';
    button.dataset.role = role;
    const orKey = shortcut ? ` (or hold ${shortcut.label})` : '';
    if (role === 'toggle') {
      const on = listenState !== 'off';
      button.setAttribute('aria-pressed', String(on));
      button.setAttribute('aria-label', on ? 'Stop listening' : 'Start listening');
      button.title = on
        ? 'Listening for your microphone: click to stop'
        : `Click to listen for your push-to-talk microphone${orKey}`;
    } else {
      // A held button is momentary, not a toggle: no pressed state.
      button.removeAttribute('aria-pressed');
      if (role === 'hold') {
        button.setAttribute('aria-label', 'Hold to talk');
        button.title = `Hold to talk${orKey}`;
      } else {
        const hint = shortcut ? `hold ${shortcut.label} to talk` : 'off';
        button.setAttribute('aria-label', `Voice input: ${hint}`);
        button.title = shortcut ? `Hold ${shortcut.label} to talk` : 'Voice input is off';
      }
    }
    if (shortcut) button.setAttribute('aria-keyshortcuts', shortcut.aria);
    else button.removeAttribute('aria-keyshortcuts');
  }

  /**
   * Take the server's inputs and key: keep the inputs this page implements
   * and this browser can serve, and say how to talk in the box.
   * @param {string[]} serverInputs
   * @param {string} serverKey
   * @param {boolean} available - whether the server can transcribe at all
   */
  function applyInputs(serverInputs, serverKey, available) {
    const next = new Set(
      /** @type {VoiceInputKind[]} */ (
        VOICE_INPUTS.filter(
          (kind) =>
            serverInputs.includes(kind) &&
            (kind === 'mic' ? Boolean(AudioContextImpl) : Boolean(Recorder))
        )
      )
    );
    shortcut = null;
    if (next.has('key')) {
      shortcut = parseShortcut(serverKey);
      if (!shortcut) {
        next.delete('key');
        if (available) {
          onError(
            `The talk key "${serverKey}" cannot be used here (it is empty, or the page already uses it); the key input is off.`
          );
        }
      }
    }
    if (inputs.has('mic') && !next.has('mic')) stopListening();
    inputs = next;
    const ways = [
      inputs.has('mic') ? 'click the mic to listen' : '',
      holdsIcon() && shortcut
        ? `hold the mic or ${shortcut.label} to talk`
        : holdsIcon()
          ? 'hold the mic to talk'
          : shortcut
            ? `hold ${shortcut.label} to talk`
            : '',
    ].filter(Boolean);
    idlePlaceholder =
      available && ways.length ? `${basePlaceholder} (${ways.join(', or ')})` : basePlaceholder;
    button.disabled = locked && !inputs.has('mic');
  }

  // `button`: hold the icon. Pointer down starts, up (or leaving it) stops.
  const holdingIcon = () => recorder.held() && heldBy === 'button';
  button.addEventListener('pointerdown', (e) => {
    if (!holdsIcon()) return;
    e.preventDefault();
    void start('button');
  });
  for (const type of ['pointerup', 'pointerleave', 'pointercancel']) {
    button.addEventListener(type, () => {
      if (holdingIcon()) stop();
    });
  }
  // The same from the keyboard while the icon has focus.
  button.addEventListener('keydown', (e) => {
    if (!holdsIcon()) return;
    if ((e.key === ' ' || e.key === 'Enter') && !e.repeat) {
      e.preventDefault();
      void start('button');
    }
  });
  button.addEventListener('keyup', (e) => {
    if (holdingIcon() && (e.key === ' ' || e.key === 'Enter')) stop();
  });
  // `mic`: a click turns listening on or off. With only `key`, the icon only
  // shows the state, so a click says which key to hold.
  button.addEventListener('click', () => {
    if (inputs.has('mic')) {
      if (listenState === 'off') void startListening();
      else stopListening();
    } else if (!inputs.has('button') && shortcut) {
      onError(`Hold ${shortcut.label} to talk.`);
    }
  });

  /**
   * Whether the talk key is this chat's to take now: no layer in front, and
   * focus not in an input outside the chat.
   */
  function keyIsFree() {
    if (layerOpen()) return false;
    const active = document.activeElement;
    if (!isEditable(active) || active === textarea) return true;
    return Boolean(container && active && container.contains(active));
  }

  /** @param {KeyboardEvent} e */
  function onKeyDown(e) {
    if (e.key === 'Escape' && recState() !== 'idle') {
      cancel();
      return;
    }
    // `key`: the talk key down starts, letting go of it or one of its
    // modifiers stops. It never types; repeats are ignored.
    if (!shortcut || !inputs.has('key') || !matchesShortcut(e, shortcut)) return;
    if (button.hidden || locked || listenState !== 'off' || e.isComposing) return;
    if (!isActive() || !keyIsFree()) return;
    e.preventDefault();
    if (e.repeat || recState() !== 'idle') return;
    void start('key');
  }
  /** @param {KeyboardEvent} e */
  function onKeyUp(e) {
    if (recorder.held() && heldBy === 'key' && shortcut && releasesShortcut(e, shortcut)) stop();
  }
  // Switching window mid-hold loses the key-up: stop rather than record on.
  function onBlur() {
    if (recorder.held() && heldBy === 'key') stop();
  }
  // A hidden page (another tab, a minimised window) stops the microphone.
  function onVisibility() {
    if (document.hidden) {
      cancel();
      stopListening();
    }
  }
  // So does the chat leaving the screen (the terminal in its place).
  function onSurface() {
    if (!disposed && !isActive()) {
      cancel();
      stopListening();
    }
  }
  document.addEventListener('keydown', onKeyDown);
  document.addEventListener('keyup', onKeyUp);
  window.addEventListener('blur', onBlur);
  document.addEventListener('visibilitychange', onVisibility);
  onSurfaceChange(onSurface);

  render();

  return {
    button,
    inputs: () => [...inputs],
    async checkAvailability() {
      /** @type {import('./chat-client.js').SpeechStatus | null} */
      let status = null;
      try {
        status = await fetchSpeechStatus();
      } catch {
        status = null;
      }
      const available = Boolean(status?.available);
      applyInputs(status?.inputs ?? [], status?.key ?? '', available);
      button.hidden = !(available && inputs.size > 0);
      render();
      return !button.hidden;
    },
    setDisabled(disabled) {
      locked = disabled;
      button.disabled = disabled && !inputs.has('mic');
      if (disabled) cancel();
    },
    cancel,
    dispose() {
      disposed = true;
      cancel();
      stopListening();
      document.removeEventListener('keydown', onKeyDown);
      document.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('blur', onBlur);
      document.removeEventListener('visibilitychange', onVisibility);
    },
  };
}

/**
 * Start voice input as one of the chat's features (chat-features.js): the
 * mic icon sits before Send, problems are told in the chat's log, changes of
 * state are spoken through the chat's live region (chat-announce.js), the
 * talk key acts only while the chat is the surface on screen, and voice
 * pauses whenever the message box is locked (a hand-off), as typing does.
 * @param {{ textarea: HTMLTextAreaElement, sendBtn: HTMLButtonElement, container: HTMLElement }} ctx
 * @returns {VoiceInput}
 */
export function initChatVoice(ctx) {
  const { textarea, sendBtn, container } = ctx;
  const voice = createVoiceInput({
    textarea,
    container,
    onError: (message) => void postChatNotice(message),
    announce: (text) => emitChat('notice', { text }),
    isActive: () => !isTerminalSurface() && container.getClientRects().length > 0,
  });
  sendBtn.parentElement?.prepend(voice.button);
  const follow = () => voice.setDisabled(textarea.disabled);
  new MutationObserver(follow).observe(textarea, {
    attributes: true,
    attributeFilter: ['disabled'],
  });
  follow();
  void voice.checkAvailability();
  return voice;
}
