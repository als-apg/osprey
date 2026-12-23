/* OSPREY Web Terminal — runtime safety switches
 *
 * The switches' live state, read from GET /api/safety-switches, and the one
 * sentence that says a switch is off, in the banner words the same read
 * serves. A view that shows the live state watches every re-read
 * (watchSafetySwitches), so a change frame re-draws it. */

import { fetchJSON } from './api.js';
import { postChatNotice } from './chat-events.js';
import { timeWords } from './settings-page/page.js';
import { showUndoNotice } from './undo-notice.js';

/**
 * One row of `GET /api/safety-switches`.
 * @typedef {object} SafetySwitch
 * @property {string} name
 * @property {string} label
 * @property {boolean} on
 * @property {string | null} off_by
 * @property {number | null} off_at  epoch seconds
 * @property {string | null} [reason]  why it was turned off, when one was given
 * @property {number | null} [until]  epoch seconds it comes back on by itself; none for open-ended
 * @property {boolean} [unreadable]  the switch store could not be read, so it reads on
 */

/**
 * The served words a switch held off is told in (the live switches' `banner`).
 * @typedef {{ off: string, until: string, set_by: string }} OffWords
 */

/** The change notice the server broadcasts when a switch moves. */
export const SAFETY_SWITCH_FRAME = 'safety_switch';

/** How long the "turned off" notice stays up. */
const NOTICE_MS = 8000;

/** @type {Map<string, boolean>} last on-state seen per switch, to notice changes */
const lastSeen = new Map();

/**
 * The switches as one read returned them.
 * @typedef {{switches: SafetySwitch[], canChange: boolean}} SafetySwitchState
 */

/** @type {Set<(state: SafetySwitchState) => void>} */
const watchers = new Set();

/**
 * Call *watcher* with every re-read of the switches.
 * @param {(state: SafetySwitchState) => void} watcher
 * @returns {() => void}  stops the calls
 */
export function watchSafetySwitches(watcher) {
  watchers.add(watcher);
  return () => {
    watchers.delete(watcher);
  };
}

/**
 * Whether *data* is a safety-switch change notice.
 * @param {{type?: string}} data
 * @returns {boolean}
 */
export function isSafetySwitchFrame(data) {
  return data?.type === SAFETY_SWITCH_FRAME;
}

/**
 * Re-read the switches, re-render the rows, and tell the operator about any
 * feature that is off and was not known to be off. Called on a change frame
 * and whenever the event stream (re)opens, since SSE has no replay.
 * @returns {Promise<void>}
 */
export async function refreshSafetySwitches() {
  /** @type {{switches: SafetySwitch[], can_change: boolean, copy?: OffWords}} */
  let data;
  try {
    data = await fetchJSON('/api/safety-switches');
  } catch {
    return; // an older server, or a missed read: the next frame or open retries
  }
  const switches = Array.isArray(data?.switches) ? data.switches : [];
  const words = data?.copy;
  for (const sw of switches) {
    const before = lastSeen.get(sw.name);
    if (!sw.on && before !== false) {
      if (words) announce(offSentence(sw, words));
    } else if (sw.on && before === false) {
      announce(`${sw.label} is back on.`);
    }
    lastSeen.set(sw.name, sw.on);
  }
  const canChange = data?.can_change === true;
  for (const watcher of [...watchers]) watcher({ switches, canChange });
}

/**
 * Tell the operator in the chat when the chat is on screen, else in a notice.
 * @param {string} message
 */
function announce(message) {
  if (!postChatNotice(message)) showUndoNotice({ message, durationMs: NOTICE_MS });
}

/**
 * `text` closed by a full stop unless it already ends a sentence.
 * @param {string} text
 */
function closed(text) {
  return /[.!?]$/.test(text) ? text : `${text}.`;
}

/**
 * The sentence for a switch held off: "Code review is off for your login
 * until 16:00. Set by carol 14:02: reason." The end time only when the
 * switch-off has one, the reason only when one was given.
 * @param {SafetySwitch} sw
 * @param {OffWords} words
 * @returns {string}
 */
export function offSentence(sw, words) {
  const until = typeof sw.until === 'number' ? ` ${words.until} ${timeWords(sw.until)}` : '';
  let text = `${sw.label} ${words.off}${until}.`;
  const at = typeof sw.off_at === 'number' ? timeWords(sw.off_at) : '';
  const who = [sw.off_by ?? '', at].filter(Boolean).join(' ');
  if (who) {
    const reason = typeof sw.reason === 'string' ? sw.reason.trim() : '';
    text += ` ${closed(`${words.set_by} ${who}${reason ? `: ${reason}` : ''}`)}`;
  }
  return text;
}

/**
 * The rules file as it is written, cut into spans: a heading line, a list item
 * with the indented lines that continue it, or any other line.
 * @param {string} rules
 * @returns {Array<[string, string]>}  [class, text] pairs
 */
export function rulesSpans(rules) {
  /** @type {Array<[string, string]>} */
  const spans = [];
  for (const line of rules.replace(/\n$/, '').split('\n')) {
    const last = spans[spans.length - 1];
    if (last && last[0] === 'code-review-rule' && /^\s+\S/.test(line)) {
      last[1] += `\n${line}`;
    } else if (line.startsWith('#')) {
      spans.push(['code-review-rules-heading', line]);
    } else {
      spans.push([/^[-*] /.test(line) ? 'code-review-rule' : '', line]);
    }
  }
  return spans;
}

/** Forget what was seen; for tests. */
export function _resetSafetySwitchesForTest() {
  lastSeen.clear();
  watchers.clear();
}
