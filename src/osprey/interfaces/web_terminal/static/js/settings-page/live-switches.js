// @ts-check
/* OSPREY Web Terminal — the admin's own live switches
 *
 * A live switch turns one check off for the admin's own login and acts at
 * once; it is never a proposed change and never adds a line to the tray.
 *
 * The first screen opens with one banner per check held off, above the search
 * box: "<check> is off for your login[ until <time>]. Set by <who> <time>[:
 * <reason>]." with "Turn back on". The end time is there only when the
 * switch-off has one, the reason only when one was given. A store that cannot
 * be read says so instead, and every check then reads on.
 *
 * Each switch lives under its check on the Checks screen, marked "live", with
 * "Turn off" (the dialog: why and how many hours, both optional; no hours
 * keeps it off until it is turned back on) or "Turn back on". A move the
 * server refuses shows the served sentence where the admin acted and leaves
 * the switch as it was. A switch goes by its check's own name.
 *
 * Every word comes from the overview's `live` words; the state comes from its
 * switches and then from every re-read of GET /api/safety-switches, so a
 * `safety_switch` frame redraws the banner. Only the admin's first screen
 * carries `live`, so a regular login sees no banner and no switch.
 */

import { el } from '/design-system/js/dom.js';
import { fadeOutOverlay } from '../modal-overlay.js';
import { mountSettingsDialog } from './dialog.js';
import { refreshSafetySwitches, watchSafetySwitches } from '../safety-switches.js';
import { postAnswer, sentenceOf, unanswered } from './draft.js';
import { registerSettingsBanner, textEl, timeWords } from './page.js';

/**
 * The live switches' words (the manifest's `checks.copy.live_switches`).
 * @typedef {{
 *   live: string,
 *   for_my_login?: string,
 *   meanwhile?: Record<string, string>,
 *   turn_off?: string,
 *   turn_on?: string,
 *   dialog: {
 *     title: string, reason: string, optional: string, hours: string,
 *     no_hours: string, turn_off: string, cancel: string,
 *   },
 *   banner?: { off: string, until: string, set_by: string, unreadable: string, bare_launch: string },
 *   refused?: Record<string, string>,
 * }} LiveCopy
 */

/**
 * One switch as the overview's `live` and GET /api/safety-switches serve it.
 * @typedef {{
 *   name: string,
 *   label: string,
 *   on: boolean,
 *   off_by: string | null,
 *   off_at: number | null,
 *   reason?: string | null,
 *   until?: number | null,
 *   unreadable?: boolean,
 *   meanwhile?: string | null,
 * }} LiveSwitch
 */

/**
 * The admin's own switches and their words, if the overview serves them.
 * @param {import('./page.js').SettingsOverview} overview
 * @returns {{ switches: LiveSwitch[], copy: LiveCopy } | null}
 */
export function liveOf(overview) {
  const live = /** @type {any} */ (overview)?.live;
  if (!live || !live.copy) return null;
  return { switches: Array.isArray(live.switches) ? live.switches : [], copy: live.copy };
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
 * until 16:00. Set by carol 14:02: reason."
 * @param {LiveSwitch} sw
 * @param {LiveCopy} copy
 */
function offWords(sw, copy) {
  const words = /** @type {NonNullable<LiveCopy['banner']>} */ (copy.banner);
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
 * Post a move; the served sentence when it is refused, else null. A move that
 * never reached the server, or a refusal without a sentence, says *unreachable*.
 * @param {string} name
 * @param {{ state: 'on' | 'off', reason?: string, hours?: number }} move
 * @param {string} [unreachable]
 * @returns {Promise<string | null>}
 */
export async function moveSwitch(name, move, unreachable = '') {
  const answer = await postAnswer(`/api/safety-switches/${encodeURIComponent(name)}`, move).catch(
    unanswered
  );
  if (answer.ok) return null;
  const fallback = unreachable || String(answer.status);
  // status 0: the move never reached the server, and its detail is a script error
  return answer.status === 0 ? fallback : sentenceOf(answer.body, fallback);
}

/**
 * A small button.
 * @param {string} text
 * @param {string} [variant]
 */
function button(text, variant = '') {
  const node = /** @type {HTMLButtonElement} */ (el('button', `osprey-btn sm ${variant}`.trim()));
  node.type = 'button';
  node.textContent = text;
  return node;
}

/**
 * The line a refusal is said on, hidden until there is one.
 * @param {string} [className]
 */
function saidLine(className = 'line warn live-switch-error') {
  const said = textEl('', className);
  said.setAttribute('role', 'alert');
  said.hidden = true;
  return said;
}

/**
 * Turn a switch back on from *trigger*; a refusal is said on *said* and the
 * switch stays off.
 * @param {LiveSwitch} sw
 * @param {LiveCopy} copy
 * @param {HTMLButtonElement} trigger
 * @param {HTMLElement} said
 */
async function turnOn(sw, copy, trigger, said) {
  trigger.disabled = true;
  said.hidden = true;
  const refused = await moveSwitch(sw.name, { state: 'on' }, copy.refused?.unreachable);
  if (refused) {
    said.textContent = refused;
    said.hidden = false;
    trigger.disabled = false;
    return;
  }
  await refreshSafetySwitches();
}

/**
 * The switch-off dialog: the switch, what turning it off means, why
 * (optional) and how many hours (optional; none keeps it off until it is
 * turned back on). A refusal stays in the dialog and nothing changes.
 * @param {LiveSwitch} sw
 * @param {LiveCopy} copy
 */
function openOffDialog(sw, copy) {
  const words = copy.dialog;
  const overlay = el('div', 'settings-review-overlay');
  const dialog = el('div', 'settings-review-dialog live-switch-dialog');
  dialog.setAttribute('role', 'dialog');
  dialog.setAttribute('aria-modal', 'true');
  dialog.dataset.switch = sw.name;
  const heading = textEl(words.title, 'settings-confirm-title');
  heading.id = 'live-switch-dialog-title';
  dialog.setAttribute('aria-labelledby', heading.id);
  dialog.append(heading, textEl(sw.label, 'line live-switch-name'));
  const meanwhile = sw.meanwhile ?? copy.meanwhile?.[sw.name] ?? null;
  if (meanwhile) dialog.appendChild(textEl(meanwhile, 'line sec'));

  const fields = el('div', 'live-switch-fields');
  const reasonLabel = el('label', 'live-switch-field');
  reasonLabel.append(textEl(words.reason, '', 'span'), textEl(` ${words.optional}`, 'sec', 'span'));
  const reason = /** @type {HTMLInputElement} */ (
    el('input', 'osprey-field-input live-switch-reason')
  );
  reason.type = 'text';
  reason.autocomplete = 'off';
  reasonLabel.appendChild(reason);
  const hoursLabel = el('label', 'live-switch-field');
  hoursLabel.append(textEl(words.hours, '', 'span'));
  const hours = /** @type {HTMLInputElement} */ (
    el('input', 'osprey-field-input live-switch-hours')
  );
  hours.type = 'number';
  hours.min = '0';
  hours.step = 'any';
  hoursLabel.appendChild(hours);
  fields.append(reasonLabel, hoursLabel, textEl(words.no_hours, 'line sec'));
  dialog.appendChild(fields);

  const said = saidLine('line warn review-error');
  dialog.appendChild(said);
  const actions = el('div', 'settings-review-actions');
  const cancel = button(words.cancel, 'ghost');
  const ok = button(words.turn_off, 'primary');
  actions.append(cancel, ok);
  dialog.appendChild(actions);
  overlay.appendChild(dialog);

  const hoursValue = () => {
    const text = hours.value.trim();
    if (text === '') return null;
    const value = Number(text);
    return Number.isFinite(value) && value > 0 ? value : NaN;
  };
  hours.addEventListener('input', () => {
    ok.disabled = Number.isNaN(hoursValue());
  });

  const close = () => {
    document.removeEventListener('keydown', onKey);
    fadeOutOverlay(overlay);
  };
  /** @param {KeyboardEvent} event */
  const onKey = (event) => {
    if (event.key === 'Escape') close();
  };
  document.addEventListener('keydown', onKey);
  cancel.addEventListener('click', close);
  ok.addEventListener('click', async () => {
    const until = hoursValue();
    if (Number.isNaN(until)) return;
    /** @type {{ state: 'off', reason?: string, hours?: number }} */
    const move = { state: 'off' };
    const why = reason.value.trim();
    if (why) move.reason = why;
    if (until !== null) move.hours = until;
    ok.disabled = cancel.disabled = true;
    said.hidden = true;
    const refused = await moveSwitch(sw.name, move, copy.refused?.unreachable);
    if (refused) {
      said.textContent = refused;
      said.hidden = false;
      ok.disabled = cancel.disabled = false;
      return;
    }
    close();
    await refreshSafetySwitches();
  });
  mountSettingsDialog(overlay);
  reason.focus();
}

/**
 * The banners for *switches*: one per switch held off, or the could-not-be-read
 * sentence, and the restart sentence when the server served one.
 * @param {HTMLElement} holder
 * @param {LiveSwitch[]} switches
 * @param {LiveCopy} copy
 * @param {string | null} bareLaunch
 */
function drawBanners(holder, switches, copy, bareLaunch) {
  const words = /** @type {NonNullable<LiveCopy['banner']>} */ (copy.banner);
  /** @type {HTMLElement[]} */
  const parts = [];
  if (switches.some((sw) => sw.unreadable)) {
    const banner = el('div', 'settings-banner');
    banner.appendChild(textEl(words.unreadable, 'grow', 'span'));
    parts.push(banner);
  }
  const off = switches.filter((sw) => !sw.on);
  for (const sw of off) {
    const banner = el('div', 'settings-banner');
    banner.dataset.switch = sw.name;
    const said = saidLine();
    const back = button(copy.turn_on ?? '');
    back.addEventListener('click', () => void turnOn(sw, copy, back, said));
    banner.append(textEl(offWords(sw, copy), 'grow', 'span'), back, said);
    parts.push(banner);
  }
  if (off.length && bareLaunch) parts.push(textEl(bareLaunch, 'line sec settings-banner-note'));
  holder.replaceChildren(...parts);
  holder.hidden = parts.length === 0;
}

/**
 * What a draw shows of *switches*, so a re-read that changed nothing leaves
 * the screen (and any refusal said on it) as it is.
 * @param {LiveSwitch[]} switches
 * @returns {string}
 */
function shownOf(switches) {
  return JSON.stringify(
    switches.map((sw) => [sw.name, sw.on, sw.off_by, sw.off_at, sw.reason, sw.until, sw.unreadable])
  );
}

/** @type {import('./page.js').BannerRenderer} */
function renderBanners(holder, context) {
  const live = liveOf(context.overview);
  if (!live) return undefined;
  const served = /** @type {any} */ (context.overview).banner;
  const bareLaunch = typeof served?.bare_launch === 'string' ? served.bare_launch : null;
  let shown = shownOf(live.switches);
  drawBanners(holder, live.switches, live.copy, bareLaunch);
  const stop = watchSafetySwitches(({ switches }) => {
    if (!holder.isConnected || shownOf(switches) === shown) return;
    shown = shownOf(switches);
    drawBanners(holder, switches, live.copy, bareLaunch);
  });
  // The overview is read once per opening; the live state may have moved since.
  void refreshSafetySwitches();
  return stop;
}

/**
 * The admin's switch under its check, in one line: the served "off for my
 * login" words and the "live" mark, then the one button that moves it. The
 * line states no on or off of its own; the check's row and the off sentence
 * under it already say it. Turning off goes through the switch-off dialog,
 * turning back on acts at once; neither ever stages a line in the tray.
 * @param {LiveSwitch} sw
 * @param {LiveCopy} copy
 * @returns {HTMLElement}
 */
export function inlineSwitch(sw, copy) {
  const row = el('div', 'live-control');
  row.dataset.switch = sw.name;
  const head = el('div', 'row');
  const lbl = el('span', 'lbl');
  lbl.append(textEl(copy.for_my_login ?? '', '', 'span'), textEl(copy.live, 'live-tag', 'span'));
  const ctl = el('span', 'val ctl');
  const said = saidLine();
  if (sw.on) {
    const off = button(copy.turn_off ?? '');
    off.addEventListener('click', () => openOffDialog(sw, copy));
    ctl.appendChild(off);
  } else {
    const back = button(copy.turn_on ?? '');
    back.addEventListener('click', () => void turnOn(sw, copy, back, said));
    ctl.appendChild(back);
  }
  head.append(lbl, ctl);
  row.append(head, said);
  return row;
}

registerSettingsBanner(renderBanners);
