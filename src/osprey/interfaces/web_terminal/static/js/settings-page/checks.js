// @ts-check
/* OSPREY Web Terminal — the settings page's Checks detail
 *
 * Read side: the two intro sentences, then limits, code review and watchdog,
 * each with its value as text from GET /api/settings/checks. While code
 * review is on, its rows say what happens when it objects, the time limit and
 * the reviewer's rules, quoted from GET /api/code-review (whose file path is
 * never shown).
 *
 * A setting the login may propose carries its native control on its row,
 * drawn from the row's `change` object: the limits mode as a dropdown over
 * its two served values (turning the check off is never offered), code
 * review as a switch, what it does when it objects as a dropdown, its time
 * limit as a number ending in "Add to proposed changes", and each watchdog
 * as a switch: "turn on" for one the deployment ships switched off beside
 * "turn off" for a running one. A control stages a line in the tray
 * (draft.js); the row then reads "proposed" with the marks the server
 * returned. A row the login may not propose shows why; a login with no tray
 * sees values only and the one no-tray line.
 *
 * Live state comes from GET /api/safety-switches, which every login reads: a
 * check its switch has turned off reads in amber with who turned it off and
 * when, and a change frame re-draws the detail. Only the admin, and only when
 * the server says the switches may move, gets each switch's row under its
 * check; any other login sees no switch control at all. That row is a live
 * control, set apart from the proposable switch on the check's own row: it
 * carries the served "live" mark, acts at once through the live-switches
 * dialog, and never stages a line in the tray.
 */

import { fetchJSON } from '../api.js';
import {
  offSentence,
  refreshSafetySwitches,
  rulesSpans,
  switchRow,
  watchSafetySwitches,
} from '../safety-switches.js';
import { el } from '/design-system/js/dom.js';
import { renderState } from '/design-system/js/panel-state.js';
import { liveRowOf, openOffDialog } from './live-switches.js';
import { registerSettingsDetail, textEl } from './page.js';
import {
  NO_STAGING,
  addButton,
  changesOf,
  errorNote,
  followDraft,
  liveStaging,
  noTrayLine,
  offersControl,
  proposedNote,
  refusalNote,
  selectControl,
  shownValue,
  switchControl,
} from './draft.js';

/** @typedef {import('./draft.js').RowChange} RowChange */
/** @typedef {import('./draft.js').Staging} Staging */

/**
 * `GET /api/settings/checks`.
 * @typedef {{
 *   label: string,
 *   intro: string[],
 *   limits: { label: string, on: boolean, mode: string, value: string, change?: RowChange },
 *   code_review: {
 *     label: string,
 *     on: boolean,
 *     readable: boolean,
 *     value: string | null,
 *     change?: RowChange,
 *     level: { label: string, value: string | null, change?: RowChange },
 *     time_limit: { label: string, value: number | null, change?: RowChange },
 *     rules: { label: string, body: string | null },
 *   },
 *   watchdog: {
 *     label: string,
 *     on: boolean,
 *     value: string | null,
 *     meaning: string,
 *     rows?: Array<{ name: string, label: string, on: boolean, change: RowChange }>,
 *   },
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

/** How each limits mode reads in its dropdown, by `control_system.limits_checking.mode`. */
const MODE_WORDS = Object.freeze(
  /** @type {Record<string, string>} */ ({
    optional: 'written without a range check',
    exclusive: 'writes refused',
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
 * Put a setting's control on its row: the control where the login may
 * propose it, then the "proposed" note or why there is no control. Returns
 * the row's staging error line, if any, to go under it.
 * @param {HTMLElement} row
 * @param {Staging} staging
 * @param {RowChange | undefined} change
 * @param {(change: RowChange) => HTMLElement} control
 * @returns {HTMLElement[]}
 */
function withControl(row, staging, change, control) {
  if (offersControl(staging, change)) {
    const holder = el('span', 'val ctl');
    holder.appendChild(control(change));
    row.appendChild(holder);
  }
  for (const note of [proposedNote(staging, change), refusalNote(staging, change)]) {
    if (note) row.appendChild(note);
  }
  const error = errorNote(staging, change);
  return error ? [row, error] : [row];
}

/**
 * The time limit: a number ending in "Add to proposed changes".
 * @param {Staging} staging
 * @param {RowChange} change
 * @param {string} label
 */
function numberControl(staging, change, label) {
  const wrap = el('span', 'number-control');
  const input = /** @type {HTMLInputElement} */ (el('input', 'osprey-field-input'));
  input.type = 'number';
  input.min = '0';
  input.setAttribute('aria-label', label);
  const shown = shownValue(staging, change);
  input.value = shown === null || shown === undefined ? '' : String(shown);
  if (staging.line(change.handle)) input.classList.add('is-proposed');
  const add = addButton(staging);
  const sync = () => {
    add.disabled = input.value.trim() === '' || !Number.isFinite(Number(input.value));
  };
  input.addEventListener('input', sync);
  add.addEventListener('click', () => staging.stage(change.handle, Number(input.value)));
  sync();
  wrap.append(input, add);
  return wrap;
}

/**
 * The watchdog row's value: on or off, then what it watches for.
 * @param {ChecksPayload['watchdog']} watchdog
 */
function watchdogValue(watchdog) {
  return `${watchdog.on ? 'on' : (watchdog.value ?? 'off')}; ${watchdog.meaning}`;
}

/**
 * The admin's live switch under its check: the shared switch row, marked live
 * with the served word, whose off goes through the live-switches dialog, the
 * one switch-off dialog. It posts to the switch itself and never to the tray.
 * @param {SafetySwitch} sw
 * @param {import('./live-switches.js').LiveCopy} copy  the live row's words
 */
function liveControl(sw, copy) {
  const row = switchRow(sw, true, refreshSafetySwitches, {
    offDialog: (s) => openOffDialog(s, copy),
  });
  row.classList.add('live-control');
  if (copy.live)
    row.querySelector('.safety-switch-text')?.appendChild(textEl(copy.live, 'live-tag', 'span'));
  return row;
}

/**
 * Code review's rows while it is on: when it objects, the time limit and the
 * reviewer's rules quoted.
 * @param {ChecksPayload['code_review']} review
 * @param {string | null} rules
 * @param {Staging} staging
 * @returns {HTMLElement[]}
 */
function reviewDetails(review, rules, staging) {
  /** @type {HTMLElement[]} */
  const parts = [];
  const level = review.level.value;
  if (level) {
    const word = (/** @type {any} */ value) => LEVEL_WORDS[value] ?? String(value);
    parts.push(
      ...withControl(valueRow(review.level.label, word(level)), staging, review.level.change, (c) =>
        selectControl(staging, c, review.level.label, word)
      )
    );
  }
  if (review.time_limit.value !== null) {
    const label = review.time_limit.label;
    parts.push(
      ...withControl(
        valueRow(label, `${review.time_limit.value} s`),
        staging,
        review.time_limit.change,
        (c) => numberControl(staging, c, label)
      )
    );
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
 * One row per watchdog, the running ones first, each with its switch. The
 * row reads the served label; the id only marks the row (`data-name`).
 * @param {NonNullable<ChecksPayload['watchdog']['rows']>} rows
 * @param {Staging} staging
 * @returns {HTMLElement[]}
 */
function watchdogRows(rows, staging) {
  return rows.flatMap((watchdog) => {
    const row = valueRow(watchdog.label, watchdog.on ? 'on' : 'off', !watchdog.on);
    row.classList.add('watchdog-row');
    row.dataset.name = watchdog.name;
    return withControl(row, staging, watchdog.change, (c) =>
      switchControl(staging, c, watchdog.label)
    );
  });
}

/**
 * Draw the detail.
 * @param {HTMLElement} body
 * @param {ChecksPayload} data
 * @param {{
 *   rules?: string | null,
 *   live?: SafetySwitchState | null,
 *   admin?: boolean,
 *   staging?: Staging,
 *   liveCopy?: import('./live-switches.js').LiveCopy | null,
 * }} [extra]
 *   the reviewer's rules text, the switches' live state, whether the viewer is
 *   the admin, what the controls read and call (values only without it), and
 *   the live row's words for the admin's live switches
 */
export function drawChecks(body, data, extra = {}) {
  const staging = extra.staging ?? NO_STAGING;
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
   * @param {(row: HTMLElement) => HTMLElement[]} [control]  puts the check's own control on its row
   */
  const block = (check, label, value, off, details = [], control = (row) => [row]) => {
    const node = el('div', 'settings-check');
    node.dataset.check = check;
    const sw = switchFor(check);
    const liveOff = sw !== null && !sw.on;
    node.append(...control(valueRow(label, value, off || liveOff)));
    if (sw && liveOff) node.appendChild(textEl(offSentence(sw), 'line warn live-off'));
    // The control needs the live row's words: without them there is no dialog to turn it off in.
    if (sw && showSwitches && extra.liveCopy) node.appendChild(liveControl(sw, extra.liveCopy));
    node.append(...details);
    return node;
  };

  const review = data.code_review;
  /** @type {HTMLElement[]} */
  const parts = (data.intro ?? []).map((line) => textEl(line, 'line sec'));
  const noTray = noTrayLine(staging);
  if (noTray) parts.unshift(noTray);
  const modeWord = (/** @type {any} */ value) => MODE_WORDS[value] ?? String(value);
  parts.push(
    el('div', 'rule'),
    block('limits', data.limits.label, data.limits.value, !data.limits.on, [], (row) =>
      withControl(row, staging, data.limits.change, (c) =>
        selectControl(staging, c, data.limits.label, modeWord)
      )
    ),
    block(
      'code-review',
      review.label,
      review.on ? 'on' : (review.value ?? 'off'),
      !review.on,
      review.on ? reviewDetails(review, extra.rules ?? null, staging) : [],
      (row) =>
        withControl(row, staging, review.change, (c) => switchControl(staging, c, review.label))
    ),
    block(
      'watchdog',
      data.watchdog.label,
      watchdogValue(data.watchdog),
      !data.watchdog.on,
      watchdogRows(data.watchdog.rows ?? [], staging)
    )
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
  const changes = changesOf(context.overview);
  const staging = changes ? liveStaging(changes) : NO_STAGING;
  const liveCopy = liveRowOf(context.overview)?.copy ?? null;
  let current = live;
  const redraw = () => drawChecks(body, data, { rules, live: current, admin, staging, liveCopy });
  redraw();
  const stop = watchSafetySwitches((state) => {
    if (!body.isConnected) {
      stop();
      return;
    }
    current = state;
    redraw();
  });
  followDraft(body, changes, redraw);
}

registerSettingsDetail('checks', renderChecks);
