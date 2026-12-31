// @ts-check
/**
 * OSPREY Channel Finder — Machine-state dialogs
 *
 * The actions of the Machine state view (machine-state.js): the menu that
 * chooses a side, the menu of a saved state, and the dialogs that save a
 * state, mark the reference and delete a state. One menu and one dialog can
 * be open at a time.
 *
 * A refusal shows in the dialog in the application's words, and the dialog
 * stays open. A dialog left before the answer says how it ended in a toast.
 * `done` runs after every answer, a refusal too: an answer can be lost after
 * the change was made.
 */

import {
  facilityInstant,
  facilityWallClock,
  facilityZoneLabel,
} from '/design-system/js/facility-time.js';
import { closePopover, openPopover } from '/design-system/js/popover.js';
import { showToast } from '/design-system/js/toast.js';
import { timeText } from './channel-page-sections.js';
import { LABELS } from './labels.js';
import { deleteState, markReference, saveState, unmarkReference } from './machine-state-api.js';
import { SOURCES } from './machine-state-render.js';
import { esc, messageOf } from './utils.js';

/** @typedef {import('./machine-state-api.js').Availability} Availability */
/** @typedef {import('./machine-state-api.js').Side} Side */
/** @typedef {import('./machine-state-api.js').Status} Status */
/** @typedef {import('./machine-state-api.js').Summary} Summary */
/** @typedef {import('./machine-state-render.js').SideModel} SideModel */

/**
 * What every dialog needs from the view: `opener` finds the control that takes
 * the focus back, and `done` reads the saved states again.
 * @typedef {{ opener: () => Element|null, done: () => void }} Host
 */

/** The longest name and comment the application takes. */
const NAME_MAX = 120;
const COMMENT_MAX = 4000;
/** How long a message is shown that says what is missing or wrong. */
const NOTICE_MS = 8000;

/** @type {HTMLDialogElement|null} */
let dialog = null;
/** @type {HTMLElement|null} */
let menu = null;

/** A change made in part: its dialog has nothing left to send. */
class DoneInPartError extends Error {}

/** @param {Summary} state @returns {string} */
const nameOf = (state) => state.name ?? state.id;

/** Close whatever is open here; the view calls it when it is left. */
export function closeDialogs() {
  dialog?.close();
  closeMenu();
}

// ---- The dialog ----

/**
 * Open a dialog whose form `send` sends: it answers with the message to show
 * once the dialog is closed, or throws the refusal.
 * @param {Host & {
 *   name: string,
 *   title: string,
 *   body: string,
 *   label: string,
 *   busy: string,
 *   danger?: boolean,
 *   send: (values: FormData) => Promise<{ message: string, partial?: boolean }>,
 * }} options - `body` is markup; `label` is the button's, `busy` its text meanwhile
 */
function openDialog({ name, title, body, label, busy, danger = false, send, opener, done }) {
  closeDialogs();
  const el = document.createElement('dialog');
  dialog = el;
  el.className = 'ms-dialog';
  el.dataset.dialog = name;
  el.setAttribute('aria-labelledby', 'ms-dialog-title');
  el.innerHTML = `
    <form class="ms-form">
      <h2 class="ms-dialog-title" id="ms-dialog-title">${esc(title)}</h2>
      <fieldset class="ms-fields">${body}</fieldset>
      <div class="osprey-banner osprey-banner--err" role="alert" hidden><span class="osprey-banner-text"></span></div>
      <div class="ms-dialog-foot">
        <button type="button" class="osprey-btn ghost" data-dialog-cancel>Cancel</button>
        <button type="submit" class="osprey-btn ${danger ? 'danger' : 'primary'}">${esc(label)}</button>
      </div>
    </form>`;
  /** @param {string} selector @returns {HTMLElement} */
  const part = (selector) => /** @type {HTMLElement} */ (el.querySelector(selector));
  const form = /** @type {HTMLFormElement} */ (part('form'));
  const confirm = part('[type="submit"]');
  const cancel = part('[data-dialog-cancel]');
  const refused = part('[role="alert"]');
  let sending = false;

  /** @param {unknown} err */
  const refuse = (err) => {
    if (!el.isConnected) {
      showToast(`${title}: ${messageOf(err)}`, { kind: 'error', timeout: NOTICE_MS });
      return;
    }
    part('.osprey-banner-text').textContent = messageOf(err);
    refused.hidden = false;
    confirm.textContent = label;
    confirm.removeAttribute('aria-disabled');
    if (err instanceof DoneInPartError) {
      /** @type {HTMLFieldSetElement} */ (part('.ms-fields')).disabled = true;
      confirm.remove();
      cancel.textContent = 'Close';
      cancel.focus();
    }
  };

  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    if (sending) return;
    sending = true;
    refused.hidden = true;
    confirm.textContent = busy;
    // Not `disabled`, which would drop the focus.
    confirm.setAttribute('aria-disabled', 'true');
    try {
      const said = await send(new FormData(form));
      el.close();
      if (said.partial) showToast(said.message, { kind: 'warning', timeout: NOTICE_MS });
      else showToast(said.message, { kind: 'success' });
    } catch (err) {
      refuse(err);
    }
    sending = false;
    done();
  });
  cancel.addEventListener('click', () => el.close());
  // Escape closes a modal dialog too.
  el.addEventListener('close', () => {
    el.remove();
    if (dialog === el) dialog = null;
    /** @type {HTMLElement|null} */ (opener())?.focus();
  });
  document.body.append(el);
  el.showModal();
  /** @type {HTMLElement} */ (el.querySelector('input[required]') ?? cancel).focus();
}

/** @param {string} line @returns {string} */
const lineHtml = (line) => `<p>${line}</p>`;

/** @param {Summary|null} reference @returns {string} */
const nowReference = (reference) =>
  reference ? `“${esc(nameOf(reference))}” is the reference now.` : '';

/**
 * Save the values of now, or of a past moment on the page.
 * @param {Host & { count: number, moments: string[], reference: Summary|null }} options
 *   `count` is the size of the list and `moments` the ISO times of the past sides
 */
export function openSaveDialog({ count, moments, reference, ...host }) {
  /** @param {string} at @param {string} label */
  const moment = (at, label) =>
    `<label class="ms-check"><input type="radio" name="at" value="${esc(at)}"${at ? '' : ' checked'}>` +
    `<span>${esc(label)}</span></label>`;
  /** @param {string} name @param {string} label @param {string} attributes */
  const field = (name, label, attributes) =>
    `<label class="ms-field"><span class="osprey-field-name">${label}</span>` +
    `<input class="osprey-field-input" name="${name}" autocomplete="off" ${attributes}></label>`;
  openDialog({
    ...host,
    name: 'save',
    title: 'Save machine state',
    label: 'Save',
    busy: 'Saving…',
    body:
      lineHtml(
        `Reads the ${count.toLocaleString('en-US')} ${esc(LABELS.channels)} of the list` +
          `${moments.length ? '' : ' now'} and keeps their values.<br>Nothing is written to the machine.`
      ) +
      (moments.length
        ? `<div class="ms-checks" role="radiogroup" aria-label="Values of">${moment('', 'Now, from the machine')}` +
          `${moments.map((at) => moment(at, `${timeText(at)}, from the archiver`)).join('')}</div>`
        : '') +
      field('name', 'Name', `required maxlength="${NAME_MAX}"`) +
      field('comment', 'Comment (optional)', `maxlength="${COMMENT_MAX}"`) +
      '<label class="ms-check"><input type="checkbox" name="reference"><span>Make this the reference' +
      `${reference ? ` <small>${nowReference(reference)}</small>` : ''}</span></label>`,
    send: async (values) => {
      const at = String(values.get('at') ?? '') || undefined;
      const saved = await saveState({
        name: String(values.get('name')),
        comment: String(values.get('comment')),
        at,
      });
      const missing = saved.missing_count ?? 0;
      const channels = missing === 1 ? LABELS.channel : LABELS.channels;
      const message =
        `“${nameOf(saved)}” is saved.` +
        (missing ? ` ${missing.toLocaleString('en-US')} ${channels} gave no value.` : '');
      if (values.get('reference')) {
        try {
          await markReference(saved.id);
        } catch (err) {
          throw new DoneInPartError(
            `${message} It is not marked as the reference: ${messageOf(err)}`
          );
        }
      }
      return { message, partial: missing > 0 };
    },
  });
}

/** @param {Summary} state @param {Summary|null} reference @param {Host} host */
function openMarkDialog(state, reference, host) {
  openDialog({
    ...host,
    name: 'mark',
    title: 'Mark as reference',
    label: 'Mark as reference',
    busy: 'Marking…',
    body:
      lineHtml(`“${esc(nameOf(state))}” becomes the reference for every login.`) +
      (reference ? lineHtml(nowReference(reference)) : ''),
    send: async () => {
      await markReference(state.id);
      return { message: `“${nameOf(state)}” is the reference now.` };
    },
  });
}

/** @param {Summary} state @param {Host} host */
function openUnmarkDialog(state, host) {
  openDialog({
    ...host,
    name: 'unmark',
    title: 'Remove the reference mark',
    label: 'Remove mark',
    busy: 'Removing…',
    body:
      lineHtml(`“${esc(nameOf(state))}” stays saved.`) +
      lineHtml('No state is the reference then.'),
    send: async () => {
      await unmarkReference(state.id);
      return { message: `“${nameOf(state)}” is no longer the reference.` };
    },
  });
}

/** @param {Summary} state @param {Host} host */
function openDeleteDialog(state, host) {
  const when = state.at ? ` of ${esc(timeText(state.at))}` : '';
  openDialog({
    ...host,
    name: 'delete',
    title: 'Delete machine state',
    label: 'Delete',
    busy: 'Deleting…',
    danger: true,
    body:
      lineHtml(`“${esc(nameOf(state))}”${when} is deleted for every login.`) +
      lineHtml('It cannot be restored.'),
    send: async () => {
      await deleteState(state.id);
      return { message: `“${nameOf(state)}” is deleted.` };
    },
  });
}

// ---- The menus ----

function closeMenu() {
  if (!menu) return;
  closePopover(menu);
  menu.remove();
  menu = null;
}

/**
 * Open a menu at its button, or close it when it is that button's already.
 * @param {HTMLElement} anchor
 * @param {{ label: string, role: 'dialog'|'menu', place: 'below-start'|'beside-right', html: string }} content
 * @returns {HTMLElement|null} the open menu
 */
function openMenu(anchor, { label, role, place, html }) {
  if (menu && anchor.getAttribute('aria-expanded') === 'true') {
    closePopover(menu);
    return null;
  }
  closeMenu();
  menu = document.createElement('div');
  menu.id = 'ms-menu';
  menu.className = 'osprey-popover ms-menu';
  menu.hidden = true;
  menu.setAttribute('role', role);
  menu.setAttribute('aria-label', label);
  menu.innerHTML = html;
  document.body.append(menu);
  openPopover(menu, anchor, { place });
  return menu;
}

/**
 * An entry of a menu. One that is `off` stays in reach of the keyboard, so its
 * note, which says why, can be read.
 * @param {{ data: string, text: string, notes?: string[], checked?: boolean, off?: boolean, danger?: boolean }} item
 *   `data` and `text` are markup, `notes` text
 * @returns {string}
 */
function itemHtml({ data, text, notes = [], checked, off = false, danger = false }) {
  const role =
    checked === undefined ? 'role="menuitem"' : `role="menuitemradio" aria-checked="${checked}"`;
  return (
    `<button type="button" class="osprey-popover-item ms-item${danger ? ' danger' : ''}" ${role} ${data}` +
    `${off ? ' aria-disabled="true"' : ''}><span class="ms-st-name">${text}</span>` +
    `${notes.map((note) => `<small>${esc(note)}</small>`).join('')}</button>`
  );
}

/**
 * The entry a press in a menu is on, unless it is off.
 * @param {Event} event
 * @returns {DOMStringMap}
 */
function pressed(event) {
  const target = event.target instanceof Element ? event.target : null;
  const item = /** @type {HTMLElement|null} */ (target?.closest('.ms-item'));
  return item && item.getAttribute('aria-disabled') !== 'true' ? item.dataset : {};
}

/**
 * The time a side shows, else now, in ISO form.
 * @param {SideModel|null} shown
 * @returns {string}
 */
function startTime(shown) {
  const at = shown?.side.startsWith('at:')
    ? shown.side.slice(3)
    : (shown?.read ?? shown?.state)?.at;
  return at ?? new Date().toISOString();
}

/**
 * Choose what a side is: now, a saved state, or a past time.
 * @param {{
 *   anchor: HTMLElement,
 *   shown: SideModel|null,
 *   other: Side|null,
 *   states: Summary[],
 *   archive: Availability,
 *   pick: (side: Side) => void,
 * }} options - `shown` is the side as it is, `other` the one it is compared with
 */
export function openSideMenu({ anchor, shown, other, states, archive, pick }) {
  const start = startTime(shown);
  const wall = facilityWallClock(start).slice(0, 19).replace(' ', 'T');
  const usable = states.filter((state) => !state.unusable);
  const items = [
    itemHtml({
      data: 'data-side="now"',
      text: 'Now',
      notes: [other === 'now' ? 'the other side is now' : 'read from the machine'],
      checked: shown?.side === 'now',
      off: other === 'now',
    }),
    usable.length ? '<div class="osprey-popover-sep" role="separator"></div>' : '',
    ...usable.map((state) =>
      itemHtml({
        data: `data-side="state:${esc(state.id)}"`,
        text: `${esc(nameOf(state))}${state.reference ? '<span class="ms-tag">reference</span>' : ''}`,
        notes: [`${timeText(state.at)}${state.source ? ` · ${SOURCES[state.source]}` : ''}`],
        checked: state.id === shown?.state?.id,
      })
    ),
  ];
  const past = archive.available
    ? '<form class="ms-at" novalidate><label class="ms-field"><span class="osprey-field-name">Archiver at a past time ' +
      `(<span class="ms-zone">${esc(facilityZoneLabel(start))}</span>)</span>` +
      `<input class="osprey-field-input" type="datetime-local" step="1" value="${esc(wall)}"></label>` +
      '<p class="ms-at-refused" role="alert" hidden>Enter a date and a time.</p>' +
      '<button type="submit" class="osprey-btn block">Compare this time</button></form>'
    : `<p class="alarms-muted ms-at">${esc(archive.reason)}</p>`;
  const pop = openMenu(anchor, {
    label: 'Choose what to compare',
    role: 'dialog',
    place: 'below-start',
    html:
      `<div role="menu" aria-label="Now and the saved states">${items.join('')}</div>` +
      `<div class="osprey-popover-sep"></div>${past}`,
  });
  if (!pop) return;
  /** @type {HTMLElement|null} */ (pop.querySelector('[aria-checked="true"]'))?.focus();
  /** @param {Side} side */
  const take = (side) => {
    closePopover(pop);
    pick(side);
  };
  pop.addEventListener('click', (event) => {
    const { side } = pressed(event);
    if (side) take(/** @type {Side} */ (side));
  });
  const input = pop.querySelector('input');
  const filled = facilityInstant(wall);
  /**
   * The time in the field, or null for none. In the hour the clock shows twice
   * a typed time is the earlier one; the unchanged field stays the time it was
   * filled from, which can be the later one.
   */
  const chosen = () => {
    const at = facilityInstant(input?.value ?? '');
    if (Number.isNaN(at)) return null;
    return at === filled ? start : new Date(at).toISOString().replace('.000Z', 'Z');
  };
  input?.addEventListener('input', () => {
    const name = pop.querySelector('.ms-zone');
    if (name) name.textContent = facilityZoneLabel(chosen() ?? undefined);
  });
  pop.querySelector('form')?.addEventListener('submit', (event) => {
    event.preventDefault();
    const at = chosen();
    if (at) take(`at:${at}`);
    else /** @type {HTMLElement} */ (pop.querySelector('.ms-at-refused')).hidden = false;
  });
}

/**
 * The actions of a saved state: mark it as the reference or take the mark
 * away, and delete it.
 * @param {Host & { anchor: HTMLElement, state: Summary, reference: Summary|null }} options
 */
export function openStateMenu({ anchor, state, reference, ...host }) {
  const mark = state.reference
    ? itemHtml({ data: 'data-act="unmark"', text: 'Remove the reference mark…' })
    : state.unusable
      ? ''
      : itemHtml({ data: 'data-act="mark"', text: 'Mark as reference…' });
  const pop = openMenu(anchor, {
    label: `Actions for ${nameOf(state)}`,
    role: 'menu',
    // Beside, it moves up where the state is at the foot of the window.
    place: 'beside-right',
    html:
      mark +
      itemHtml({
        data: 'data-act="delete"',
        text: 'Delete…',
        notes: state.reference
          ? ['This state is the reference. Mark another one, or none, first.']
          : [],
        off: state.reference,
        danger: !state.reference,
      }),
  });
  pop?.addEventListener('click', (event) => {
    const { act } = pressed(event);
    if (!act) return;
    closePopover(pop);
    if (act === 'mark') openMarkDialog(state, reference, host);
    else if (act === 'unmark') openUnmarkDialog(state, host);
    else openDeleteDialog(state, host);
  });
}

/**
 * Open the menu or the dialog of a button of the view: `save`, `pick-a`,
 * `pick-b`, or `state-actions` with the state's id.
 * @param {HTMLElement} control
 * @param {Host & {
 *   status: Status,
 *   states: Summary[],
 *   a: SideModel|null,
 *   b: SideModel,
 *   pick: (sides: { a?: Side, b?: Side }) => void,
 * }} page - what the view shows, and `pick` to compare other sides
 */
export function openAction(control, { status, states, a, b, pick, ...host }) {
  const { action, id } = control.dataset;
  const reference = states.find((state) => state.reference) ?? null;
  if (action === 'save') {
    const sides = new Set([a?.side, b.side]);
    const moments = [...sides].flatMap((side) => (side?.startsWith('at:') ? side.slice(3) : []));
    openSaveDialog({ count: status.channel_count, moments, reference, ...host });
    return;
  }
  if (action === 'state-actions') {
    const state = states.find((each) => each.id === id);
    if (state) openStateMenu({ anchor: control, state, reference, ...host });
    return;
  }
  const [key, shown, other] = action === 'pick-a' ? ['a', a, b] : ['b', b, a];
  openSideMenu({
    anchor: control,
    shown,
    other: other?.side ?? null,
    states,
    archive: status.archive,
    pick: (side) => pick({ [key]: side }),
  });
}
