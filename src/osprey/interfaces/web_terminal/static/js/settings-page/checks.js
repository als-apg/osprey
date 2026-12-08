// @ts-check
/* OSPREY Web Terminal — the settings page's Checks detail
 *
 * Read side: the two intro sentences, then limits, code review and watchdog,
 * each with its value as text from GET /api/settings/checks. While code
 * review is on, its rows say what happens when it objects, the time limit and
 * the reviewer's rules, quoted from GET /api/code-review (whose file path is
 * never shown).
 *
 * Live state comes from GET /api/safety-switches, which every login reads: a
 * check its switch has turned off reads in amber with who turned it off and
 * when, and a change frame re-draws the detail. Only the admin, and only when
 * the server says the switches may move, gets each switch's row under its
 * check; any other login sees no switch control at all.
 */

import { fetchJSON } from '../api.js';
import { rulesSpans } from '../code-review-tab.js';
import { offSentence, switchRow, watchSafetySwitches } from '../safety-switches.js';
import { el } from '/design-system/js/dom.js';
import { renderState } from '/design-system/js/panel-state.js';
import { registerSettingsDetail, textEl } from './page.js';

/**
 * `GET /api/settings/checks`.
 * @typedef {{
 *   label: string,
 *   intro: string[],
 *   limits: { label: string, on: boolean, mode: string, value: string },
 *   code_review: {
 *     label: string,
 *     on: boolean,
 *     readable: boolean,
 *     value: string | null,
 *     level: { label: string, value: string | null },
 *     time_limit: { label: string, value: number | null },
 *     rules: { label: string, body: string | null },
 *   },
 *   watchdog: { label: string, on: boolean, value: string | null, meaning: string },
 * }} ChecksPayload
 */

/** @typedef {import('../safety-switches.js').SafetySwitch} SafetySwitch */
/** @typedef {import('../safety-switches.js').SafetySwitchState} SafetySwitchState */

/** What code review does when it objects, by `code_review.level`. */
const LEVEL_WORDS = Object.freeze(
  /** @type {Record<string, string>} */ ({
    flag: 'flags it',
    block: 'stops the run',
  })
);

/** The switch each check's live state is read from. */
const CHECK_SWITCH = Object.freeze({ 'code-review': 'code_review', watchdog: 'watchdog' });

/**
 * A label and its value as text, one 36 px row.
 * @param {string} label
 * @param {string} value
 * @param {boolean} [warn]
 */
function valueRow(label, value, warn = false) {
  const row = el('div', 'row');
  const lbl = el('span', 'lbl');
  lbl.textContent = label;
  const val = el('span', warn ? 'val warn' : 'val');
  val.textContent = value;
  row.append(lbl, val);
  return row;
}

/**
 * The watchdog row's value: on or off, then what it watches for.
 * @param {ChecksPayload['watchdog']} watchdog
 */
function watchdogValue(watchdog) {
  return `${watchdog.on ? 'on' : (watchdog.value ?? 'off')}; ${watchdog.meaning}`;
}

/**
 * Code review's rows while it is on: when it objects, the time limit and the
 * reviewer's rules quoted.
 * @param {ChecksPayload['code_review']} review
 * @param {string | null} rules
 * @returns {HTMLElement[]}
 */
function reviewDetails(review, rules) {
  /** @type {HTMLElement[]} */
  const parts = [];
  const level = review.level.value;
  if (level) parts.push(valueRow(review.level.label, LEVEL_WORDS[level] ?? level));
  if (review.time_limit.value !== null) {
    parts.push(valueRow(review.time_limit.label, `${review.time_limit.value} s`));
  }
  const body = review.rules.body ?? rules;
  if (body) {
    parts.push(textEl(review.rules.label, 'ghead'));
    const quote = el('pre', 'mono reviewer-rules');
    for (const [, text] of rulesSpans(body)) quote.append(text, '\n');
    parts.push(quote);
  }
  return parts;
}

/**
 * Draw the detail.
 * @param {HTMLElement} body
 * @param {ChecksPayload} data
 * @param {{ rules?: string | null, live?: SafetySwitchState | null, admin?: boolean }} [extra]
 *   the reviewer's rules text, the switches' live state, and whether the viewer is the admin
 */
export function drawChecks(body, data, extra = {}) {
  const live = extra.live ?? { switches: [], canChange: false };
  const showSwitches = extra.admin === true && live.canChange;
  /** @param {string} check */
  const switchFor = (check) => {
    const name = /** @type {Record<string, string>} */ (CHECK_SWITCH)[check];
    return name ? (live.switches.find((sw) => sw.name === name) ?? null) : null;
  };

  /**
   * @param {string} check
   * @param {string} label
   * @param {string} value
   * @param {boolean} off  off in the render
   * @param {HTMLElement[]} [details]
   */
  const block = (check, label, value, off, details = []) => {
    const node = el('div', 'settings-check');
    node.dataset.check = check;
    const sw = switchFor(check);
    const liveOff = sw !== null && !sw.on;
    node.appendChild(valueRow(label, value, off || liveOff));
    if (sw && liveOff) node.appendChild(textEl(offSentence(sw), 'line warn live-off'));
    if (sw && showSwitches) node.appendChild(switchRow(sw, true));
    node.append(...details);
    return node;
  };

  const review = data.code_review;
  /** @type {HTMLElement[]} */
  const parts = (data.intro ?? []).map((line) => textEl(line, 'line sec'));
  parts.push(
    el('div', 'rule'),
    block('limits', data.limits.label, data.limits.value, !data.limits.on),
    block(
      'code-review',
      review.label,
      review.on ? 'on' : (review.value ?? 'off'),
      !review.on,
      review.on ? reviewDetails(review, extra.rules ?? null) : []
    ),
    block('watchdog', data.watchdog.label, watchdogValue(data.watchdog), !data.watchdog.on)
  );
  body.replaceChildren(...parts);
}

/** @returns {Promise<SafetySwitchState | null>} */
async function readSwitches() {
  try {
    const data = await fetchJSON('/api/safety-switches');
    return {
      switches: Array.isArray(data?.switches) ? data.switches : [],
      canChange: data?.can_change === true,
    };
  } catch {
    return null;
  }
}

/** @returns {Promise<string | null>} */
async function readRules() {
  try {
    const data = await fetchJSON('/api/code-review');
    return typeof data?.rules === 'string' ? data.rules : null;
  } catch {
    return null;
  }
}

/** @type {import('./page.js').DetailRenderer} */
export function renderChecks(body, context) {
  void loadChecks(body, context);
}

/**
 * @param {HTMLElement} body
 * @param {Parameters<import('./page.js').DetailRenderer>[1]} context
 */
async function loadChecks(body, context) {
  renderState(body, { loading: true, message: `Loading ${context.label}` });
  /** @type {ChecksPayload} */
  let data;
  /** @type {SafetySwitchState | null} */
  let live;
  try {
    [data, live] = await Promise.all([fetchJSON('/api/settings/checks'), readSwitches()]);
  } catch {
    if (body.isConnected) body.replaceChildren(textEl(`${context.label} unavailable.`, 'line sec'));
    return;
  }
  const rules =
    data.code_review.on && data.code_review.rules.body === null ? await readRules() : null;
  if (!body.isConnected) return;
  const admin = context.overview.admin === true;
  drawChecks(body, data, { rules, live, admin });
  const stop = watchSafetySwitches((state) => {
    if (!body.isConnected) {
      stop();
      return;
    }
    drawChecks(body, data, { rules, live: state, admin });
  });
}

registerSettingsDetail('checks', renderChecks);
