// @ts-check
/* OSPREY Web Terminal — the settings page's Checks detail
 *
 * Read side: the two intro sentences, then limits and code review, each with
 * its value as text from GET /api/settings/checks, then the Watchdogs group:
 * its heading with the count and no value, and one row per watchdog, its
 * name, its served sentence, its switch and the button that opens its own
 * text in the text reader, read-only (the running ones first). While code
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
 * Code review and each watchdog read one served state: on, off in this build,
 * or off for your login until a time, set by whom, with the reason when one
 * was given. A check held off reads in amber, and so does code review off in
 * the build; a watchdog shipped switched off does not. A `safety_switch` frame re-reads
 * the detail, so the state follows every move. Only the admin, and only when
 * the server says the switches may move, gets each switch once under its
 * check, in one line: "off for my login" with the served "live" mark and its
 * button, and only for a check that runs in this build: a check off in the
 * build has nothing to turn off. The line states no second on or off beside
 * the check's own, acts at once through the switch-off dialog, and never
 * stages a line in the tray.
 *
 * Limits, code review and the Watchdogs group are the section's tree
 * children: each block carries `data-toc` equal to the child's name, so
 * selecting the child scrolls the detail there. Each watchdog is a child of
 * the group whose target names it (kind `watchdog`), which draws its text.
 */

import { fetchJSON } from '../api.js';
import { rulesSpans, watchSafetySwitches } from '../safety-switches.js';
import { el } from '/design-system/js/dom.js';
import { renderState } from '/design-system/js/panel-state.js';
import { inlineSwitch, liveOf } from './live-switches.js';
import { drawText } from './text-pane.js';
import {
  openTarget,
  registerSettingsDetail,
  registerSettingsTreeChildren,
  textEl,
  timeWords,
} from './page.js';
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
 * A check's one served state: `on`, `build` (off in this build) or `login`
 * (held off for this login by its live switch, with who, when and why).
 * @typedef {{
 *   kind: 'on' | 'build' | 'login',
 *   value: string,
 *   set_by?: string,
 *   by?: string | null,
 *   at?: number | null,
 *   until_word?: string,
 *   until?: number,
 *   reason?: string,
 * }} CheckState
 */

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
 *     state: CheckState,
 *   },
 *   watchdog: { label: string, count: number, rows: Watchdog[] },
 * }} ChecksPayload
 */

/**
 * One watchdog of the Watchdogs group: its id (`name`, the row's identity
 * only), its name, its one served sentence, its own text and its switch.
 * @typedef {{
 *   name: string,
 *   label: string,
 *   on: boolean,
 *   does: string,
 *   text: import('./text-pane.js').WholeText & { body: string },
 *   change?: RowChange,
 *   state: CheckState,
 * }} Watchdog
 */

/** The kind a target names a watchdog's text by. */
const WATCHDOG_KIND = 'watchdog';

/** @typedef {import('../safety-switches.js').SafetySwitch} SafetySwitch */
/** @typedef {import('./page.js').SettingsTarget} SettingsTarget */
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
 * A check's state in words: "off for your login until 16:00, set by carol:
 * beam study". The end time only when there is one, the reason only when one
 * was given.
 * @param {CheckState} state
 * @returns {string}
 */
function stateWords(state) {
  if (state.kind !== 'login') return state.value;
  const until =
    typeof state.until === 'number' ? ` ${state.until_word} ${timeWords(state.until)}` : '';
  const who = state.by ? `, ${state.set_by} ${state.by}` : '';
  const reason = typeof state.reason === 'string' && state.reason ? `: ${state.reason}` : '';
  return `${state.value}${until}${who}${reason}`;
}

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
 * The Watchdogs group: its heading with the count, then one row per watchdog
 * (its name and its switch, then its sentence and the button that opens its
 * text), then the admin's live switch once.
 * @param {ChecksPayload['watchdog']} group
 * @param {Staging} staging
 * @param {{ read: string, open: (target: SettingsTarget) => void }} reader
 * @returns {HTMLElement[]}
 */
function watchdogRows(group, staging, reader) {
  const head = el('div', 'row watchdog-group');
  head.appendChild(textEl(group.label, 'lbl', 'span'));
  head.appendChild(textEl(`(${group.count})`, 'cnt sec', 'span'));
  return [
    head,
    ...group.rows.flatMap((watchdog) => {
      const row = el('div', 'row watchdog-row');
      row.dataset.name = watchdog.name;
      row.appendChild(textEl(watchdog.label, 'lbl', 'span'));
      // A watchdog shipped switched off is no alarm: only one held off for this login reads amber.
      const held = watchdog.state.kind === 'login';
      row.appendChild(textEl(stateWords(watchdog.state), held ? 'val warn' : 'val', 'span'));
      const lines = withControl(row, staging, watchdog.change, (c) =>
        switchControl(staging, c, watchdog.label)
      );
      const about = el('div', 'row watchdog-does');
      about.dataset.name = watchdog.name;
      about.appendChild(textEl(watchdog.does, 'val sec', 'span'));
      if (reader.read) {
        const button = /** @type {HTMLButtonElement} */ (
          el('button', 'osprey-btn sm ghost read-text')
        );
        button.type = 'button';
        button.textContent = reader.read;
        button.addEventListener('click', () =>
          reader.open({ section: 'checks', kind: WATCHDOG_KIND, name: watchdog.name })
        );
        about.appendChild(button);
      }
      return [...lines, about];
    }),
  ];
}

/**
 * Draw one watchdog's own text in the text reader: its title row, its two
 * header lines and Formatted | Markdown. It stages nothing, so it reads only.
 * @param {HTMLElement} body
 * @param {Watchdog} watchdog
 * @param {import('./text-pane.js').TextWords} words
 */
function drawWatchdogText(body, watchdog, words) {
  const { text } = watchdog;
  drawText(
    body,
    text,
    { instructions: { items: [{ name: watchdog.name, body: text.body }] }, texts: [text] },
    words,
    null
  );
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
 *   read?: string,
 *   open?: (target: SettingsTarget) => void,
 * }} [extra]
 *   the reviewer's rules text, the switches' live state, whether the viewer is
 *   the admin, what the controls read and call (values only without it), the
 *   overview's live words for the admin's live switches, the served words of a
 *   watchdog's "Read its text" button and what it opens
 */
export function drawChecks(body, data, extra = {}) {
  const staging = extra.staging ?? NO_STAGING;
  const live = extra.live ?? { switches: [], canChange: false };
  const showSwitches = extra.admin === true && live.canChange;
  /**
   * Whether *check* runs in this build: a check off in the build has nothing to turn off.
   * @param {string} check
   */
  const runs = (check) =>
    check === 'code-review'
      ? data.code_review.state.kind !== 'build'
      : check === 'watchdog' && data.watchdog.rows.some((row) => row.state.kind !== 'build');
  /** @param {string} check */
  const switchFor = (check) => {
    const name = /** @type {Record<string, string>} */ (CHECK_SWITCH)[check];
    return name ? (live.switches.find((sw) => sw.name === name) ?? null) : null;
  };

  /**
   * @param {string} check
   * @param {HTMLElement[]} head  the check's own rows, its value row first
   * @param {HTMLElement[]} [details]
   */
  const block = (check, head, details = []) => {
    const node = el('div', 'settings-check');
    node.dataset.check = check;
    node.dataset.toc = check;
    const sw = switchFor(check);
    node.append(...head);
    // The control needs the live row's words: without them there is no dialog to turn it off in.
    // A check that runs nothing has nothing to turn off.
    if (sw && showSwitches && extra.liveCopy && runs(check))
      node.appendChild(inlineSwitch(sw, extra.liveCopy));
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
    block(
      'limits',
      withControl(
        valueRow(data.limits.label, data.limits.value, !data.limits.on),
        staging,
        data.limits.change,
        (c) => selectControl(staging, c, data.limits.label, modeWord)
      )
    ),
    block(
      'code-review',
      withControl(
        valueRow(review.label, stateWords(review.state), review.state.kind !== 'on'),
        staging,
        review.change,
        (c) => switchControl(staging, c, review.label)
      ),
      review.on ? reviewDetails(review, extra.rules ?? null, staging) : []
    ),
    block(
      'watchdog',
      watchdogRows(data.watchdog, staging, {
        read: extra.read ?? '',
        open: extra.open ?? openTarget,
      })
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
  const words = /** @type {Record<string, string>} */ (context.overview?.frame ?? {});
  const watchdog =
    context.kind === WATCHDOG_KIND && context.name
      ? (data.watchdog.rows.find((row) => row.name === context.name) ?? null)
      : null;
  if (watchdog) {
    drawWatchdogText(body, watchdog, words);
    return;
  }
  const admin = context.overview.admin === true;
  const changes = changesOf(context.overview);
  const staging = changes ? liveStaging(changes) : NO_STAGING;
  const liveCopy = liveOf(context.overview)?.copy ?? null;
  let current = live;
  const read = words.read_its_text ?? '';
  const redraw = () =>
    drawChecks(body, data, { rules, live: current, admin, staging, liveCopy, read });
  redraw();
  // A move changes the served state, so the detail is read again before it redraws.
  /** @param {SafetySwitchState} state */
  const reread = async (state) => {
    try {
      data = await fetchJSON('/api/settings/checks');
    } catch {
      return;
    }
    if (!body.isConnected) return;
    current = state;
    redraw();
  };
  const stop = watchSafetySwitches((state) => {
    if (!body.isConnected) {
      stop();
      return;
    }
    void reread(state);
  });
  followDraft(body, changes, redraw);
}

/**
 * The section's tree children, in the order the detail draws them; the
 * Watchdogs group holds one child per watchdog, which opens its text.
 * @param {ChecksPayload} data
 * @returns {Array<import('./tree.js').TreeChild>}
 */
function checkChildren(data) {
  return [
    { name: 'limits', label: data.limits.label },
    { name: 'code-review', label: data.code_review.label },
    {
      name: 'watchdog',
      label: data.watchdog.label,
      kids: data.watchdog.rows.map((row) => ({
        name: row.name,
        label: row.label,
        kind: WATCHDOG_KIND,
      })),
    },
  ];
}

registerSettingsDetail('checks', renderChecks);
registerSettingsTreeChildren('checks', async () =>
  checkChildren(await fetchJSON('/api/settings/checks'))
);
