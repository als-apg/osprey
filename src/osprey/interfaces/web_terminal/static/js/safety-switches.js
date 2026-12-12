/* OSPREY Web Terminal — runtime safety switches
 *
 * The row is shared: the settings page's Checks detail draws each switch with
 * it under its check, so a switch looks and moves the same wherever it
 * appears. A view that shows the switches' live state watches every re-read
 * (watchSafetySwitches), so a change frame re-draws it. */

import { formatFacilityTime } from '/design-system/js/facility-time.js';

import { apiRequest, fetchJSON } from './api.js';
import { postChatNotice } from './chat-events.js';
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

/** The change notice the server broadcasts when a switch moves. */
export const SAFETY_SWITCH_FRAME = 'safety_switch';

/** Beside a toggle the tier may not move. */
export const ADMIN_LOCK_TEXT = '🔒 Set by your deployment admin';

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
  /** @type {{switches: SafetySwitch[], can_change: boolean}} */
  let data;
  try {
    data = await fetchJSON('/api/safety-switches');
  } catch {
    return; // an older server, or a missed read: the next frame or open retries
  }
  const switches = Array.isArray(data?.switches) ? data.switches : [];
  for (const sw of switches) {
    const before = lastSeen.get(sw.name);
    if (!sw.on && before !== false) {
      announce(offSentence(sw));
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
 * The sentence naming who turned a feature off and when.
 * @param {SafetySwitch} sw
 * @returns {string}
 */
export function offSentence(sw) {
  const by = sw.off_by ? ` by ${sw.off_by}` : '';
  const time = sw.off_at ? clockOf(sw.off_at) : '';
  const at = time ? ` at ${time}` : '';
  return `${sw.label} is off in this terminal${by}${at}.${untilClause(sw)}`;
}

/**
 * The facility clock time of *epochSeconds*, as hours and minutes.
 * @param {number} epochSeconds
 * @returns {string}
 */
function clockOf(epochSeconds) {
  return formatFacilityTime(epochSeconds * 1000, {
    hour: '2-digit',
    minute: '2-digit',
    hourCycle: 'h23',
  });
}

/**
 * When a switch-off with an end time comes back on, as a sentence with a
 * leading space; nothing for an open-ended one, which lasts until turned on.
 * @param {SafetySwitch} sw
 * @returns {string}
 */
function untilClause(sw) {
  return typeof sw.until === 'number' ? ` It comes back on at ${clockOf(sw.until)}.` : '';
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

/**
 * One switch: its label, its state, and a toggle that is live only for a tier
 * the server says may move it. Turning it off opens `offDialog`, the one
 * switch-off dialog, which posts the move itself; until the off is posted the
 * toggle shows on.
 * @param {SafetySwitch} sw
 * @param {boolean} canChange
 * @param {() => Promise<void>} [refresh]  re-reads the view the row sits in after a move
 * @param {{ offDialog: (sw: SafetySwitch) => void } | null} [options]  needed when *canChange*
 * @returns {HTMLElement}
 */
export function switchRow(sw, canChange, refresh = refreshSafetySwitches, options = null) {
  const bar = document.createElement('div');
  bar.className = 'hook-debug-bar safety-switch-row';
  bar.dataset.switch = sw.name;

  const text = document.createElement('div');
  text.className = 'safety-switch-text';
  const label = document.createElement('span');
  label.className = 'hook-debug-label';
  label.textContent = sw.label;
  text.appendChild(label);
  const state = document.createElement('div');
  state.className = 'safety-switch-state' + (sw.on ? '' : ' off');
  state.textContent = sw.on ? 'On, as the profile sets it.' : offSentence(sw);
  text.appendChild(state);

  const toggleLabel = document.createElement('label');
  toggleLabel.className = 'toggle-switch';
  toggleLabel.title = canChange ? `Turn ${sw.label} ${sw.on ? 'off' : 'on'}` : 'Admin tier only';
  const input = document.createElement('input');
  input.type = 'checkbox';
  input.checked = sw.on;
  input.disabled = !canChange || !options;
  input.setAttribute('aria-label', sw.label);
  const slider = document.createElement('span');
  slider.className = 'toggle-slider';
  toggleLabel.append(input, slider);
  if (options) {
    const { offDialog } = options;
    input.addEventListener('change', () => void move(sw, input, refresh, offDialog));
  }

  const right = document.createElement('span');
  right.className = 'safety-switch-lock';
  if (!canChange) {
    const lock = document.createElement('span');
    lock.textContent = ADMIN_LOCK_TEXT;
    right.appendChild(lock);
  }
  right.appendChild(toggleLabel);
  bar.append(text, right);
  return bar;
}

/**
 * @param {SafetySwitch} sw
 * @param {HTMLInputElement} input
 * @param {() => Promise<void>} refresh
 * @param {(sw: SafetySwitch) => void} offDialog
 */
async function move(sw, input, refresh, offDialog) {
  const on = input.checked;
  if (on) {
    try {
      await post(sw, true);
    } catch (err) {
      input.checked = false;
      showUndoNotice({ message: /** @type {Error} */ (err).message, durationMs: NOTICE_MS });
      return;
    }
    await refresh();
    return;
  }
  // Off waits for the dialog, which posts the move itself; until then the toggle shows on.
  input.checked = true;
  offDialog(sw);
}

/**
 * @param {SafetySwitch} sw
 * @param {boolean} on
 */
async function post(sw, on) {
  await apiRequest(`/api/safety-switches/${encodeURIComponent(sw.name)}`, {
    method: 'POST',
    json: { state: on ? 'on' : 'off' },
    errorPrefix: `Could not turn ${sw.label} ${on ? 'on' : 'off'}`,
  });
}

/** Forget what was seen; for tests. */
export function _resetSafetySwitchesForTest() {
  lastSeen.clear();
  watchers.clear();
}
