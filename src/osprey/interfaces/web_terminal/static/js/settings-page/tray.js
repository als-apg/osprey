// @ts-check
/* OSPREY Web Terminal — Settings page: the proposed changes
 *
 * The tray of this login's proposed changes, in two places. A footer pinned
 * under the page while the tray holds a line ("2 proposed changes [Review and
 * send]"), and the tray's own view: the lines grouped by section and by whom
 * they apply to, each with the value it changes, the marks the server gave
 * it, the "drafted by the assistant" tag when the assistant staged it, an
 * optional reason and Undo; then Discard all and the way out of the tray.
 *
 * A login with an admin to send to reviews and sends the whole tray as one
 * change request. A login without one keeps its tray and reads why it cannot
 * send. The admin's own lines skip the request: "Add to pull request" accepts
 * each line at once, asking the setting's name for a strict line and, when
 * the setting moved since the line was staged, showing the marks the line has
 * now and taking it only once confirmed again.
 *
 * No line ever needs a reason. The lines live on the server (draft.js), so
 * the tray survives a reload; every word is the served settings-changes copy
 * (`changes.copy`), the section labels of the first screen and the labels of
 * the rows a login may propose, apart from the page-drawn CONTROL_WORDS.
 */

import {
  BASE,
  CONTROL_WORDS,
  changesOf,
  draftLines,
  ensureDraft,
  loadDraft,
  removeLine,
  postAnswer,
  sentenceOf,
  stageLine,
  subscribeDraft,
  unanswered,
  valueWord,
  loadRowLabels,
} from './draft.js';
import { fadeOutOverlay } from '../modal-overlay.js';
import { mountSettingsDialog } from './dialog.js';
import { overviewChanged, registerSettingsFooter, registerSettingsView, textEl } from './page.js';
import { el } from '/design-system/js/dom.js';
import { hasDiff, lineLabel, textLineParts } from './diff.js';

/** @typedef {import('./draft.js').DraftLine} DraftLine */
/** @typedef {import('./draft.js').ChangesOverview} ChangesOverview */
/** @typedef {import('./page.js').SettingsOverview} SettingsOverview */

/**
 * The settings-changes words the tray prints.
 * @typedef {{
 *   tray: {
 *     count: { one: string, many: string },
 *     review_and_send: string,
 *     add_to_pull_request: string,
 *     reason: string,
 *     optional: string,
 *     every_login: string,
 *     applies_to: string,
 *     only: string,
 *     undo: string,
 *     discard_all: string,
 *     send_to: string,
 *   },
 *   review: {
 *     send: string,
 *     change: { one: string, many: string },
 *     to: string,
 *     nothing_changes: string,
 *     back: string,
 *     send_request: string,
 *   },
 *   incoming: { type_name: string, confirm_again: string },
 *   pull_request?: { entry?: { read_by?: string } },
 *   drafted: string,
 *   marks: Record<string, string>,
 * }} TrayCopy
 */

/** @param {ChangesOverview} changes @returns {TrayCopy} */
function wordsOf(changes) {
  return /** @type {TrayCopy} */ (/** @type {unknown} */ (changes.copy));
}

/** The id the tray's view opens under. */
export const TRAY_VIEW = 'tray';

/**
 * The section a line sits in: the one the server gave the line, else the
 * section its handle's row sits in.
 * @param {DraftLine} line
 * @returns {string}
 */
function lineSection(line) {
  return typeof line.section === 'string' && line.section ? line.section : sectionOf(line.handle);
}

/**
 * The section a handle's row sits in. Config keys under `approval.` are
 * Permissions rows; every other config key (and every watchdog) is a Checks
 * row.
 * @param {string} handle
 * @returns {string}
 */
export function sectionOf(handle) {
  if (handle.startsWith('limits:')) return 'channel-limits';
  if (handle.startsWith('skills:') || handle.startsWith('person-skill:')) return 'assistant';
  if (handle.startsWith('approval.')) return 'permissions';
  return 'checks';
}

/**
 * Whom a line applies to: this login alone for a line of its person file,
 * every login otherwise.
 * @param {DraftLine} line
 * @param {ChangesOverview} changes
 * @returns {string}
 */
export function reachOf(line, changes) {
  if (typeof line.reach === 'string' && line.reach) return line.reach;
  const words = wordsOf(changes).tray;
  if (line.file_kind !== 'person') return words.every_login;
  const login = typeof changes.login === 'string' && changes.login ? changes.login : null;
  return login
    ? `${words.applies_to} ${login} ${words.only}`
    : `${words.applies_to} ${CONTROL_WORDS.this_login_only}`;
}

/** @param {number} n @param {{ one: string, many: string }} words */
function counted(n, words) {
  return `${n} ${n === 1 ? words.one : words.many}`;
}

/** The admin logins a request goes to, as one name. @param {ChangesOverview} changes */
function recipients(changes) {
  return Array.isArray(changes.admins) ? changes.admins.join(', ') : '';
}

/* ---- The footer ---- */

/** @type {import('./page.js').FooterRenderer} */
export function renderTrayFooter(footer, { view, overview, open }) {
  const changes = changesOf(overview);
  if (!changes?.can_stage || view === TRAY_VIEW) return undefined;
  const bar = el('div', 'tray-bar');
  footer.appendChild(bar);
  const draw = () => {
    const lines = draftLines();
    bar.replaceChildren();
    footer.hidden = lines.length === 0;
    if (!lines.length) return;
    const words = wordsOf(changes).tray;
    const button = /** @type {HTMLButtonElement} */ (el('button', 'osprey-btn sm primary'));
    button.type = 'button';
    button.textContent = changes.admin ? words.add_to_pull_request : words.review_and_send;
    button.addEventListener('click', () => open({ section: TRAY_VIEW }));
    bar.append(textEl(counted(lines.length, words.count), 'tray-count', 'span'), button);
  };
  const stop = subscribeDraft(draw);
  draw();
  void ensureDraft().catch(() => {});
  return stop;
}

/* ---- The tray's view ---- */

/**
 * What the admin's accept of one line has met so far.
 * @typedef {{
 *   moved?: { detail: string, base_fact: any, marks: string[] },
 *   confirmed?: any,
 *   typing?: string,
 *   typed?: string,
 *   error?: string,
 * }} AdminState
 */

/** @type {import('./page.js').ViewRenderer} */
export function renderTray(body, { title, overview, back }) {
  const changes = changesOf(overview);
  if (!changes?.can_stage) {
    if (changes?.no_tray) body.appendChild(textEl(changes.no_tray, 'line sec warn no-tray'));
    return;
  }
  const copy = wordsOf(changes);
  /** @type {Map<string, string>} */
  const labels = new Map();
  /** @type {Map<string, AdminState>} */
  const admin = new Map();
  /** @type {string | null} */
  let error = null;
  let busy = false;

  /** @param {string} section */
  const sectionLabel = (section) => overview.rows.find((r) => r.id === section)?.label ?? section;

  const redraw = () => {
    const lines = draftLines();
    title.textContent = counted(lines.length, copy.tray.count);
    body.replaceChildren();
    body.classList.add('tray-view');
    for (const [key, group] of grouped(lines)) {
      const [section, reach] = key.split('\n');
      body.appendChild(textEl(`${sectionLabel(section)}, ${reach}`, 'ghead tray-group'));
      for (const line of group) body.appendChild(lineRow(line));
    }
    body.appendChild(actions(lines));
    if (error) body.appendChild(textEl(error, 'line warn tray-error'));
  };

  /** @param {DraftLine[]} lines */
  function grouped(lines) {
    const order = overview.rows.map((r) => r.id);
    /** @type {Map<string, DraftLine[]>} */
    const groups = new Map();
    const sorted = [...lines].sort((a, b) => {
      const ia = order.indexOf(lineSection(a));
      const ib = order.indexOf(lineSection(b));
      return (ia < 0 ? order.length : ia) - (ib < 0 ? order.length : ib);
    });
    for (const line of sorted) {
      const key = `${lineSection(line)}\n${reachOf(line, /** @type {ChangesOverview} */ (changes))}`;
      const group = groups.get(key) ?? [];
      group.push(line);
      groups.set(key, group);
    }
    return groups;
  }

  /** @param {string[]} marks */
  function markSpans(marks) {
    return marks
      .map((mark) =>
        copy.marks?.[mark] ? textEl(copy.marks[mark], `mark mark-${mark}`, 'span') : null
      )
      .filter((node) => node !== null);
  }

  /** @param {DraftLine} line */
  function lineRow(line) {
    const row = el('div', 'sl');
    row.dataset.handle = line.handle;
    const state = admin.get(line.id) ?? {};

    const top = el('div', 'top');
    top.appendChild(textEl(lineLabel(line, labels), 'lbl', 'span'));
    if (!hasDiff(line)) {
      const vals = el('span', 'vals mono');
      const next =
        line.new === null ? CONTROL_WORDS.removed : (line.new_word ?? valueWord(line.new));
      vals.textContent = `${line.old_word ?? valueWord(line.old)} → ${next}`;
      top.appendChild(vals);
    }
    if (line.unknown) top.appendChild(textEl(line.unknown, 'flag unknown', 'span'));
    row.appendChild(top);
    row.append(...textLineParts(line, copy.pull_request?.entry?.read_by));

    const sub = el('div', 'sub');
    const marks = state.moved ? state.moved.marks : (line.marks ?? []);
    sub.append(...markSpans(marks));
    if (line.drafted_by === 'assistant') sub.appendChild(textEl(copy.drafted, 'tag ai', 'span'));
    const reason = /** @type {HTMLInputElement} */ (el('input', 'osprey-field-input reason'));
    reason.type = 'text';
    reason.value = line.reason ?? '';
    reason.placeholder = `${copy.tray.reason} ${copy.tray.optional}`;
    reason.setAttribute('aria-label', reason.placeholder);
    reason.addEventListener('change', () => {
      if (reason.value === (line.reason ?? '')) return;
      void stageLine(line.handle, line.new, reason.value).catch(() => {});
    });
    if (!hasDiff(line)) sub.appendChild(reason);
    const undo = /** @type {HTMLButtonElement} */ (el('button', 'osprey-btn sm ghost undo'));
    undo.type = 'button';
    undo.textContent = copy.tray.undo;
    undo.addEventListener('click', () => {
      admin.delete(line.id);
      void removeLine(line.id).catch((err) => fail(err));
    });
    sub.appendChild(undo);
    row.appendChild(sub);

    if (changes?.admin) {
      if (state.moved) row.appendChild(textEl(state.moved.detail, 'line sec warn moved'));
      if (state.typing !== undefined) {
        const name = /** @type {HTMLInputElement} */ (el('input', 'osprey-field-input typed-name'));
        name.type = 'text';
        name.value = state.typing;
        name.placeholder = copy.incoming.type_name;
        name.setAttribute('aria-label', copy.incoming.type_name);
        name.addEventListener('input', () => {
          admin.set(line.id, { ...(admin.get(line.id) ?? {}), typing: name.value });
        });
        row.appendChild(name);
      }
      if (state.error) row.appendChild(textEl(state.error, 'line warn stage-error'));
    }
    return row;
  }

  /** @param {DraftLine[]} lines */
  function actions(lines) {
    const bar = el('div', 'tray-acts');
    const discard = /** @type {HTMLButtonElement} */ (el('button', 'osprey-btn sm ghost discard'));
    discard.type = 'button';
    discard.textContent = copy.tray.discard_all;
    discard.disabled = !lines.length || busy;
    discard.addEventListener('click', () => void discardAll(lines));
    bar.appendChild(discard);
    if (changes?.admin) {
      const accept = /** @type {HTMLButtonElement} */ (
        el('button', 'osprey-btn sm primary accept')
      );
      accept.type = 'button';
      const moved = lines.some((line) => admin.get(line.id)?.moved);
      accept.textContent = moved ? copy.incoming.confirm_again : copy.tray.add_to_pull_request;
      accept.disabled = !lines.length || busy;
      accept.addEventListener('click', () => void acceptAll(lines));
      bar.appendChild(accept);
    } else if (changes?.can_send) {
      const send = /** @type {HTMLButtonElement} */ (el('button', 'osprey-btn sm primary send'));
      send.type = 'button';
      send.textContent = `${copy.tray.send_to} ${recipients(/** @type {ChangesOverview} */ (changes))}`;
      send.disabled = !lines.length || busy;
      send.addEventListener('click', () => review(lines));
      bar.appendChild(send);
    } else if (changes?.no_admin) {
      bar.appendChild(textEl(changes.no_admin, 'sec warn no-admin', 'span'));
    }
    return bar;
  }

  /** @param {unknown} err */
  function fail(err) {
    error = err instanceof Error ? err.message : String(err);
    redraw();
  }

  /** @param {DraftLine[]} lines */
  async function discardAll(lines) {
    busy = true;
    error = null;
    try {
      for (const line of lines) await removeLine(line.id);
      admin.clear();
    } catch (err) {
      error = err instanceof Error ? err.message : String(err);
    } finally {
      busy = false;
      redraw();
    }
  }

  /**
   * Take each of the admin's lines straight to accepted.
   * @param {DraftLine[]} lines
   */
  async function acceptAll(lines) {
    busy = true;
    error = null;
    redraw();
    for (const line of lines) {
      const state = admin.get(line.id) ?? {};
      const answer = await postAnswer(`${BASE}/admin/send-and-accept`, {
        line_id: line.id,
        typed_name: state.typing ?? '',
        base_fact: state.moved ? state.moved.base_fact : null,
      }).catch(unanswered);
      if (answer.ok) {
        admin.delete(line.id);
        continue;
      }
      const detail = sentenceOf(answer.body, String(answer.status));
      if (answer.status === 409 && answer.body?.moved === true) {
        const marks = Array.isArray(answer.body.marks) ? answer.body.marks : [];
        admin.set(line.id, {
          ...state,
          error: undefined,
          moved: { detail, base_fact: answer.body.base_fact, marks },
        });
      } else if (answer.status === 409 && answer.body?.type_name !== false) {
        admin.set(line.id, { ...state, typing: state.typing ?? '', error: detail });
      } else {
        admin.set(line.id, { ...state, error: detail });
      }
    }
    busy = false;
    overviewChanged();
    await loadDraft().catch(() => {});
    redraw();
  }

  /**
   * The review dialog before a request goes: who it goes to, whom each
   * section's changes apply to, and when anything changes.
   * @param {DraftLine[]} lines
   */
  function review(lines) {
    const words = copy.review;
    const overlay = el('div', 'settings-review-overlay');
    const dialog = el('div', 'settings-review-dialog');
    dialog.setAttribute('role', 'dialog');
    dialog.setAttribute('aria-modal', 'true');
    const heading = textEl(
      `${words.send} ${counted(lines.length, words.change)} ${words.to} ${recipients(
        /** @type {ChangesOverview} */ (changes)
      )}?`,
      'settings-confirm-title'
    );
    heading.id = 'settings-review-title';
    dialog.setAttribute('aria-labelledby', heading.id);
    dialog.appendChild(heading);
    for (const key of grouped(lines).keys()) {
      const [section, reach] = key.split('\n');
      dialog.appendChild(textEl(`${sectionLabel(section)}, ${reach}`, 'line reach'));
    }
    dialog.appendChild(textEl(words.nothing_changes, 'line sec'));
    const said = textEl('', 'line warn review-error');
    said.hidden = true;
    dialog.appendChild(said);

    const buttons = el('div', 'settings-review-actions');
    const backButton = /** @type {HTMLButtonElement} */ (el('button', 'osprey-btn sm ghost'));
    backButton.type = 'button';
    backButton.textContent = words.back;
    const sendButton = /** @type {HTMLButtonElement} */ (el('button', 'osprey-btn sm primary'));
    sendButton.type = 'button';
    sendButton.textContent = words.send_request;
    buttons.append(backButton, sendButton);
    dialog.appendChild(buttons);
    overlay.appendChild(dialog);

    const close = () => {
      document.removeEventListener('keydown', onKey);
      fadeOutOverlay(overlay);
    };
    /** @param {KeyboardEvent} event */
    const onKey = (event) => {
      if (event.key === 'Escape') close();
    };
    document.addEventListener('keydown', onKey);
    backButton.addEventListener('click', close);
    sendButton.addEventListener('click', async () => {
      sendButton.disabled = true;
      const answer = await postAnswer(`${BASE}/send`).catch(unanswered);
      if (!answer.ok) {
        said.textContent = sentenceOf(answer.body, String(answer.status));
        said.hidden = false;
        sendButton.disabled = false;
        return;
      }
      close();
      overviewChanged();
      await loadDraft().catch(() => {});
      back();
    });
    mountSettingsDialog(overlay);
    sendButton.focus();
  }

  const stop = subscribeDraft(() => {
    if (!body.isConnected) {
      stop();
      return;
    }
    redraw();
  });
  redraw();
  void ensureDraft().catch(() => {});
  loadRowLabels(labels, () => {
    if (body.isConnected) redraw();
  });
}

registerSettingsView(TRAY_VIEW, renderTray);
registerSettingsFooter(renderTrayFooter);
