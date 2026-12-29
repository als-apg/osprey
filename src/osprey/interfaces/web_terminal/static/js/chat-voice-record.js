// @ts-check
/**
 * OSPREY Web Terminal — Simple-mode operator chat: one hold-to-talk recording.
 *
 * The microphone is opened when the hold starts and released when it ends,
 * on every path: a release before the microphone opened, a refusal, a
 * recorder that cannot start or fails midway, a cancel, and the time limit.
 * A finished recording is handed over as one clip; a hold too short to be
 * speech is reported instead, so the operator learns to hold.
 *
 * @module chat-voice-record
 */

/** The longest recording, after which it stops by itself. */
export const MAX_RECORDING_MS = 60_000;
/** A press shorter than this is taken as a tap, not speech, and dropped. */
const MIN_RECORDING_MS = 300;

export const MIC_REFUSED = 'The microphone could not be opened. Check that this page may use it.';

/**
 * The recording formats to ask the browser for, the best first: Opus in WebM
 * (Chrome, Edge, Firefox); with none supported it records its own default.
 */
const FORMATS = ['audio/webm;codecs=opus', 'audio/webm', 'audio/ogg;codecs=opus'];

/** @typedef {'idle' | 'starting' | 'recording'} RecordState */

/**
 * @typedef {object} HoldRecorder
 * @property {() => RecordState} state
 * @property {() => boolean} held - whether a hold is on (from its start until
 *   the release, cancel or failure that ends it)
 * @property {() => Promise<void>} start - begin a hold: open the microphone
 *   and record until `stop`
 * @property {() => void} stop - the hold ended: the clip is handed over
 * @property {() => void} cancel - the hold ended and the clip is dropped
 */

/**
 * Make the recorder behind the hold-to-talk inputs.
 * @param {{
 *   onClip: (clip: Blob) => void,
 *   onTooShort: () => void,
 *   onError: (message: string) => void,
 *   onChange: () => void,
 * }} handlers - onClip with each finished recording; onTooShort for a tap;
 *   onError when the microphone or the recorder fails; onChange after every
 *   change of state
 * @returns {HoldRecorder}
 */
export function createHoldRecorder({ onClip, onTooShort, onError, onChange }) {
  /** @type {RecordState} */
  let state = 'idle';
  let held = false;
  let cancelled = false;
  let startedAt = 0;
  /** @type {MediaStream | null} */
  let stream = null;
  /** @type {MediaRecorder | null} */
  let recorder = null;
  /** @type {Blob[]} */
  let chunks = [];
  /** @type {ReturnType<typeof setTimeout> | undefined} */
  let limit;

  /** @param {RecordState} next */
  function setState(next) {
    state = next;
    onChange();
  }

  function releaseMicrophone() {
    clearTimeout(limit);
    for (const track of stream?.getTracks() ?? []) track.stop();
    stream = null;
  }

  /** Drop the recording in progress, whatever its state, and say why. */
  /** @param {string} message */
  function abandon(message) {
    recorder = null;
    chunks = [];
    held = false;
    releaseMicrophone();
    setState('idle');
    onError(message);
  }

  async function start() {
    if (state !== 'idle') return;
    held = true;
    cancelled = false;
    setState('starting');
    /** @type {MediaStream} */
    let opened;
    try {
      opened = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch {
      held = false;
      setState('idle');
      onError(MIC_REFUSED);
      return;
    }
    if (!held) {
      // Released (or cancelled) while permission was being granted: nothing said.
      for (const track of opened.getTracks()) track.stop();
      setState('idle');
      return;
    }
    stream = opened;
    try {
      const mimeType = FORMATS.find((type) => MediaRecorder.isTypeSupported(type));
      const made = new MediaRecorder(stream, { mimeType });
      recorder = made;
      chunks = [];
      made.addEventListener('dataavailable', (e) => {
        if (e.data.size) chunks.push(e.data);
      });
      made.addEventListener('stop', () => {
        if (recorder === made) finish();
      });
      made.addEventListener('error', () => {
        if (recorder === made) abandon('Recording failed; the microphone may have gone away.');
      });
      made.start();
    } catch (err) {
      // A DOMException is not an Error in every realm: read the message as it is.
      const reason = String(/** @type {{ message?: string }} */ (err)?.message ?? '');
      abandon(`Recording could not start${reason ? `: ${reason}` : '.'}`);
      return;
    }
    startedAt = Date.now();
    setState('recording');
    limit = setTimeout(stop, MAX_RECORDING_MS);
  }

  function stop() {
    if (!held) return;
    held = false;
    // Released while the microphone was still opening: start() sees `held`
    // gone and records nothing.
    if (state === 'recording') recorder?.stop();
  }

  function cancel() {
    cancelled = true;
    stop();
  }

  /** The recorder stopped: hand the clip over, or say why there is none. */
  function finish() {
    const clip = new Blob(chunks, { type: recorder?.mimeType });
    recorder = null;
    chunks = [];
    held = false;
    releaseMicrophone();
    setState('idle');
    if (cancelled) return;
    if (Date.now() - startedAt < MIN_RECORDING_MS) onTooShort();
    else if (clip.size) onClip(clip);
  }

  return {
    state: () => state,
    held: () => held,
    start,
    stop,
    cancel,
  };
}
