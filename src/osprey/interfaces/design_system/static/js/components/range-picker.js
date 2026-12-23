// @ts-check
/**
 * Range picker for `.osprey-range` (primitives.css): one trigger field that
 * shows a time window, and a popover to choose it.
 *
 *     // attachRangePicker, imported from this module (/design-system/js/components/range-picker.js)
 *     const picker = attachRangePicker(document.getElementById('window'));
 *     trigger.addEventListener('range-picker:change', (e) => load(e.detail.from, e.detail.to));
 *
 * THE VALUE IS FACILITY WALL-CLOCK TEXT. A window is `{ from, to }`, each a
 * reading of the facility clock `YYYY-MM-DD HH:MM:SS`, and `to: null` means
 * now: the end follows the clock. That is the form OSPREY's backends take and
 * return, so an app hands the value to its API as it is, and the picker never
 * has to guess which zone a bare `Date` meant. Calendar days are facility
 * days; `facility-time.js` turns a reading into an instant (window length,
 * presets) and renders every label, so the picker shows the same clock as the
 * rest of the page whatever the viewer's own zone. The picker works to the
 * minute: seconds of a value it is given are dropped.
 *
 * Choosing: the popover shows quick presets (each applies at once and
 * closes), the previous and the current month, and a From / To footer.
 * A click on a day starts the window at that day's 00:00; moving the pointer
 * shades the window up to the day under it; a click on a later (or the same)
 * day ends it at that day's 24:00, the next midnight, or at now when the day
 * is today. A click on a day before the start starts again from it. Days after
 * `max` (default now) are disabled, and the months stop at the month of `max`.
 * The footer's date and time fields are typable (`24:00` is the end of a day;
 * Enter applies), its "now" box makes the end follow the clock, and Apply
 * takes the window. Cancel, Escape and a press outside leave the value as it
 * was.
 *
 * Keyboard on the days: arrows move a day or a week (across months),
 * PageUp / PageDown a month, Enter or Space picks.
 *
 * A change (Apply or a preset that changes the value) fires a bubbling
 * `range-picker:change` on the trigger with the new value as `detail`.
 * `setValue` changes it without an event.
 *
 * @module components/range-picker
 */

import { closePopover, openPopover } from '/design-system/js/popover.js';
import { facilityZone, facilityZoneLabel } from '/design-system/js/facility-time.js';
import {
  DAY_MIN,
  DAY_MS,
  HOUR_MS,
  dayKey,
  dayOf,
  instantOf,
  lengthLabel,
  monthOf,
  monthStart,
  parseParts,
  parseWall,
  pointLabel,
  timeText,
  wallAt,
  wallText,
} from '/design-system/js/components/range-picker-clock.js';
import {
  buildPopover,
  make,
  renderMonths,
  stepText,
} from '/design-system/js/components/range-picker-view.js';

/**
 * A time window in facility wall-clock text.
 * @typedef {object} RangeValue
 * @property {string} from  `YYYY-MM-DD HH:MM:SS`, the first instant.
 * @property {string | null} to  `YYYY-MM-DD HH:MM:SS`, the end (not
 *   included), or `null` for now.
 */

/**
 * A quick choice in the popover. Exactly one of `last` and `day`.
 * @typedef {object} RangePreset
 * @property {string} label  What the button says.
 * @property {number} [last]  The window is the last this many ms, up to now
 *   (or up to `max`).
 * @property {number} [day]  The window is one calendar day: `0` today so far,
 *   `-1` yesterday, `-n` the day n days ago.
 */

/**
 * @typedef {object} RangePickerOptions
 * @property {RangeValue} [value]  The window it starts with; default the last 24 h.
 * @property {RangePreset[]} [presets]  Default {@link DEFAULT_PRESETS}; `[]` shows none.
 * @property {string | null} [max]  The latest reading a window may reach, as
 *   wall-clock text; default `null`, now. With a fixed `max` there is no
 *   "now" box and picking the day of `max` ends the window at `max`.
 */

/**
 * @typedef {object} RangePickerHandle
 * @property {() => RangeValue} getValue  The current window.
 * @property {(value: RangeValue) => void} setValue  Set the window, without an
 *   event. Throws a RangeError for text that is not a wall-clock reading.
 * @property {() => void} open  Open the popover.
 * @property {() => void} close  Close it, leaving the value as it was.
 * @property {() => void} refresh  Redraw the trigger (its length for a window
 *   that ends now grows with the clock; a zone stamped late changes labels).
 * @property {() => void} destroy  Close, remove the popover and the listeners.
 */

/** @type {readonly RangePreset[]} */
export const DEFAULT_PRESETS = Object.freeze([
  { label: 'Last 6 h', last: 6 * HOUR_MS },
  { label: 'Last 24 h', last: DAY_MS },
  { label: 'Last 3 d', last: 3 * DAY_MS },
  { label: 'Last 7 d', last: 7 * DAY_MS },
  { label: 'Last 30 d', last: 30 * DAY_MS },
  { label: 'Today', day: 0 },
  { label: 'Yesterday', day: -1 },
]);

let pickerSeq = 0;

/**
 * Attach a range picker to a trigger button.
 *
 * The trigger is the app's own `<button class="osprey-field-input
 * osprey-range-trigger">`, usually in an `.osprey-field` with a label; the
 * picker fills it with the window and builds the popover at body level.
 *
 * @param {HTMLButtonElement} trigger
 * @param {RangePickerOptions} [options]
 * @returns {RangePickerHandle}
 */
export function attachRangePicker(trigger, options = {}) {
  const doc = trigger.ownerDocument;
  const presets = (options.presets ?? DEFAULT_PRESETS).slice();
  const fixedMax = options.max == null ? null : parseWall(options.max);
  if (Number.isNaN(fixedMax))
    throw new RangeError(`max is not a wall-clock reading: ${options.max}`);
  /** True when the end may follow the clock: there is no fixed `max`. */
  const live = fixedMax === null;

  /** The latest minute a window may reach. */
  const maxMinute = () => fixedMax ?? wallAt(Date.now());
  const maxDay = () => dayOf(maxMinute());

  // ---- the value ----
  /** @type {{ from: number, to: number | null }} */
  let value = { from: wallAt(Date.now() - DAY_MS), to: null };
  /** Index of the preset that set the value, or null. @type {number | null} */
  let pressed = null;

  /**
   * @param {RangeValue} next
   * @returns {{ from: number, to: number | null }}
   */
  function parseValue(next) {
    const from = parseWall(next?.from);
    const to = next?.to == null ? null : parseWall(next.to);
    if (Number.isNaN(from) || Number.isNaN(to)) {
      throw new RangeError(`not a window of wall-clock readings: ${JSON.stringify(next)}`);
    }
    return { from, to };
  }

  if (options.value) value = parseValue(options.value);

  /** @returns {RangeValue} */
  function getValue() {
    return { from: wallText(value.from), to: value.to === null ? null : wallText(value.to) };
  }

  /** Epoch ms of the end of a window. @param {number | null} to */
  const endInstant = (to) => (to === null ? Date.now() : instantOf(to));

  // ---- the trigger ----
  trigger.classList.add('osprey-range-trigger');
  trigger.setAttribute('aria-haspopup', 'dialog');
  trigger.setAttribute('aria-expanded', 'false');
  const triggerText = make(doc, 'span', 'osprey-range-text');
  const triggerLength = make(doc, 'span', 'osprey-range-length');
  trigger.replaceChildren(triggerText, triggerLength);

  function renderTrigger() {
    const zone = facilityZone();
    const from = pointLabel(value.from, false);
    const to = value.to === null ? 'now' : pointLabel(value.to, true);
    // A time shown in the viewer's zone names it (facility-time.js's rule).
    const suffix = zone.facility ? '' : ` (${facilityZoneLabel()})`;
    triggerText.replaceChildren(
      doc.createTextNode(`${from} `),
      make(doc, 'span', 'osprey-range-arrow', '→'),
      doc.createTextNode(` ${to}${suffix}`)
    );
    triggerLength.textContent = lengthLabel(endInstant(value.to) - instantOf(value.from));
  }

  // ---- the popover ----
  const parts = buildPopover(doc, presets, live);
  const { pop, presetBox, presetButtons, step, months, fromField, toField } = parts;
  const { nowBox, summary, cancel, apply, zoneLine } = parts;
  pop.id = `osprey-range-${++pickerSeq}`;

  // ---- the draft inside the popover ----
  /** @type {{ from: number, to: number | null }} */
  let draft = { ...value };
  /** 'start': the next day click starts the window; 'end': it ends it. */
  let phase = /** @type {'start' | 'end'} */ ('start');
  /** The day the pointer (or the keyboard, while ending) is on. @type {number | null} */
  let hover = null;
  /** The day that takes Tab focus in the grid. */
  let focusDay = 0;
  /** The right-hand month shown (the left one is the month before). */
  let view = 0;
  /** A typed field that does not parse, or null. @type {HTMLInputElement | null} */
  let invalid = null;

  /** The last day a window ending at *to* covers. @param {number | null} to */
  function lastDay(to) {
    if (to === null) return dayOf(wallAt(Date.now()));
    return to % DAY_MIN === 0 ? dayOf(to) - 1 : dayOf(to);
  }

  /** Show *day* in one of the two months, moving them as little as needed. @param {number} day */
  function reveal(day) {
    const month = monthOf(day);
    if (month > view) view = month;
    else if (month < view - 1) view = month + 1;
    view = Math.min(view, monthOf(maxDay()));
  }

  function buildMonths() {
    renderMonths(months, view, monthOf(maxDay()), dayOf(wallAt(Date.now())));
    paint();
  }

  /** @returns {HTMLButtonElement[]} */
  const dayButtons = () =>
    /** @type {HTMLButtonElement[]} */ (Array.from(months.querySelectorAll('.osprey-range-day')));

  /** Draw the window on the days: classes only, so hovering never rebuilds the grid. */
  function paint() {
    const top = maxDay();
    const fromDay = dayOf(draft.from);
    /** @type {number | null} */
    let endDay = null;
    let preview = false;
    if (phase === 'start') endDay = Math.max(fromDay, lastDay(draft.to));
    else if (hover !== null && hover >= fromDay) {
      endDay = hover;
      preview = true;
    }
    for (const button of dayButtons()) {
      const day = Number(button.dataset.day);
      const inside = endDay !== null && day >= fromDay && day <= endDay;
      const band = inside && endDay !== null && endDay > fromDay;
      button.disabled = day > top;
      button.tabIndex = day === focusDay ? 0 : -1;
      button.classList.toggle('is-start', day === fromDay);
      button.classList.toggle('is-end', endDay !== null && day === endDay);
      button.classList.toggle('is-band', band);
      button.classList.toggle('is-preview', band && preview);
      button.setAttribute('aria-pressed', String(day === fromDay || (inside && !preview)));
    }
  }

  /** Bring the step line, the fields and Apply in line with the draft. */
  function sync() {
    step.replaceChildren(...stepText(doc, phase));
    fromField.field.classList.toggle('is-active', phase === 'start');
    toField.field.classList.toggle('is-active', phase === 'end');
    fromField.date.value = dayKey(dayOf(draft.from));
    fromField.time.value = timeText(draft.from);
    const ending = phase === 'end';
    const to = ending ? null : draft.to;
    nowBox.checked = live && !ending && to === null;
    if (to === null) {
      toField.date.value = toField.time.value = '';
      toField.date.placeholder = ending ? 'pick a day' : 'now';
      toField.time.placeholder = ending ? '' : 'HH:MM';
    } else {
      const atMidnight = to % DAY_MIN === 0;
      toField.date.value = dayKey(atMidnight ? dayOf(to) - 1 : dayOf(to));
      toField.time.value = atMidnight ? '24:00' : timeText(to);
    }
    toField.date.disabled = toField.time.disabled = nowBox.checked;
    for (const input of [fromField.date, fromField.time, toField.date, toField.time]) {
      if (input === invalid) input.setAttribute('aria-invalid', 'true');
      else input.removeAttribute('aria-invalid');
    }
    check();
  }

  /** Show the length or what is wrong, and enable Apply only for a valid window. */
  function check() {
    let message = '';
    if (invalid) message = 'Use YYYY-MM-DD and HH:MM';
    else if (phase === 'end') message = '';
    else if ((draft.to ?? maxMinute()) > maxMinute() || draft.from > maxMinute()) {
      message = live ? 'After now' : 'After the latest time';
    } else if (endInstant(draft.to) <= instantOf(draft.from)) message = 'End before start';
    const ok = !invalid && phase === 'start' && !message;
    summary.replaceChildren();
    summary.classList.toggle('is-error', !!message);
    if (ok) {
      summary.append(
        make(
          doc,
          'span',
          'osprey-range-length',
          lengthLabel(endInstant(draft.to) - instantOf(draft.from))
        ),
        doc.createTextNode('window')
      );
    } else summary.textContent = message;
    apply.disabled = !ok;
  }

  /** @param {number} day */
  function focusOn(day) {
    const button = /** @type {HTMLElement | null} */ (
      months.querySelector(`.osprey-range-day[data-day="${day}"]`)
    );
    button?.focus({ preventScroll: true });
  }

  /**
   * The button matching *selector* that holds the event's target. Tested by
   * name, not `instanceof`: the trigger may live in another window's document.
   * @param {Event} event
   * @param {string} selector
   * @returns {HTMLButtonElement | null}
   */
  const buttonAt = (event, selector) => {
    const target = /** @type {Element | null} */ (event.target);
    const found = target?.closest?.(selector);
    return found?.nodeName === 'BUTTON' ? /** @type {HTMLButtonElement} */ (found) : null;
  };

  /** @param {number} day */
  function pick(day) {
    if (day > maxDay()) return;
    if (phase === 'start' || day < dayOf(draft.from)) {
      draft = { from: day * DAY_MIN, to: null };
      phase = 'end';
      hover = null;
    } else {
      if (day < maxDay()) draft.to = (day + 1) * DAY_MIN;
      else draft.to = live ? null : maxMinute();
      phase = 'start';
      hover = null;
    }
    invalid = null;
    focusDay = day;
    paint();
    sync();
  }

  /**
   * The field of a pair that does not parse.
   * @param {{ date: HTMLInputElement, time: HTMLInputElement }} pair
   */
  const culprit = (pair) =>
    Number.isNaN(parseParts(pair.date.value, '00:00')) ? pair.date : pair.time;

  /**
   * Read the four fields into the draft, and show the day of the end typed in.
   * @param {EventTarget | null} [typed]  The field that changed.
   * @returns {boolean} whether they parsed
   */
  function readFields(typed = null) {
    invalid = null;
    const from = parseParts(fromField.date.value, fromField.time.value || '00:00');
    if (Number.isNaN(from)) {
      invalid = culprit(fromField);
      sync();
      return false;
    }
    // An empty To is the end of what may be picked: now, or `max`.
    /** @type {number | null} */
    let to = live ? null : maxMinute();
    if (!nowBox.checked && toField.date.value.trim() !== '') {
      to = parseParts(toField.date.value, toField.time.value || '24:00');
      if (Number.isNaN(to)) {
        invalid = culprit(toField);
        sync();
        return false;
      }
    }
    draft = { from, to };
    phase = 'start';
    hover = null;
    const typedFrom = typed === fromField.date || typed === fromField.time;
    focusDay = Math.min(typedFrom ? dayOf(from) : lastDay(to), maxDay());
    reveal(focusDay);
    buildMonths();
    sync();
    return true;
  }

  /**
   * @param {{ from: number, to: number | null }} next
   * @param {number | null} preset
   */
  function commit(next, preset) {
    const before = getValue();
    value = next;
    pressed = preset;
    closePopover(pop);
    renderTrigger();
    const after = getValue();
    if (before.from !== after.from || before.to !== after.to) {
      trigger.dispatchEvent(
        new CustomEvent('range-picker:change', { bubbles: true, detail: after })
      );
    }
  }

  /** @param {RangePreset} preset @returns {{ from: number, to: number | null }} */
  function presetWindow(preset) {
    const end = fixedMax;
    const top = maxMinute();
    if (preset.last !== undefined) {
      return { from: wallAt(instantOf(top) - preset.last), to: end };
    }
    const day = dayOf(top) + Math.min(0, preset.day ?? 0);
    return { from: day * DAY_MIN, to: day === dayOf(top) ? end : (day + 1) * DAY_MIN };
  }

  function open() {
    if (!pop.hidden) return;
    draft = { ...value };
    phase = 'start';
    hover = null;
    invalid = null;
    focusDay = Math.min(lastDay(draft.to), maxDay());
    view = monthOf(focusDay);
    presetButtons.forEach((button, index) =>
      button.setAttribute('aria-pressed', String(index === pressed))
    );
    const zone = facilityZone();
    zoneLine.textContent = zone.facility
      ? `Times are facility time (${facilityZoneLabel()}).`
      : `Times are your time (${facilityZoneLabel()}); no facility zone is set.`;
    buildMonths();
    sync();
    openPopover(pop, trigger, { place: 'below-start' });
    // openPopover focused the first preset; the calendar is where a window starts.
    focusOn(focusDay);
  }

  function close() {
    if (!pop.hidden) closePopover(pop);
  }

  // ---- events ----
  const onTrigger = () => (pop.hidden ? open() : close());

  /** @param {Event} event */
  function onPresetClick(event) {
    const button = buttonAt(event, '[data-preset]');
    if (!button) return;
    const index = Number(button.dataset.preset);
    commit(presetWindow(presets[index]), index);
  }

  /** @param {Event} event */
  function onMonthsClick(event) {
    const navButton = buttonAt(event, '[data-nav]');
    if (navButton) {
      if (navButton.disabled) return;
      view = Math.min(view + Number(navButton.dataset.nav), monthOf(maxDay()));
      buildMonths();
      return;
    }
    const dayButton = buttonAt(event, '.osprey-range-day');
    if (dayButton && !dayButton.disabled) pick(Number(dayButton.dataset.day));
  }

  /** @param {Event} event */
  function onMonthsOver(event) {
    if (phase !== 'end') return;
    const dayButton = buttonAt(event, '.osprey-range-day');
    if (!dayButton || dayButton.disabled) return;
    const day = Number(dayButton.dataset.day);
    if (day === hover) return;
    hover = day;
    paint();
  }

  /** @param {KeyboardEvent} event */
  function onMonthsKey(event) {
    const dayButton = buttonAt(event, '.osprey-range-day');
    if (!dayButton) return;
    const day = Number(dayButton.dataset.day);
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      if (!dayButton.disabled) pick(day);
      return;
    }
    /** @type {Record<string, number>} */
    const steps = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -7, ArrowDown: 7 };
    let target;
    if (event.key in steps) target = day + steps[event.key];
    else if (event.key === 'PageUp' || event.key === 'PageDown') {
      const [year, month, date] = dayKey(day).split('-').map(Number);
      const shift = event.key === 'PageUp' ? -1 : 1;
      const length =
        monthStart(year * 12 + month + shift) - monthStart(year * 12 + month - 1 + shift);
      target = monthStart(year * 12 + month - 1 + shift) + Math.min(date, length) - 1;
    } else return;
    event.preventDefault();
    target = Math.min(target, maxDay());
    focusDay = target;
    if (phase === 'end') hover = target;
    const shown = view;
    reveal(target);
    if (view !== shown) buildMonths();
    else paint();
    focusOn(target);
  }

  /** @param {KeyboardEvent} event */
  function onFieldKey(event) {
    if (event.key !== 'Enter') return;
    event.preventDefault();
    if (readFields(event.target) && !apply.disabled) commit(draft, null);
  }

  function onNow() {
    draft = { from: draft.from, to: nowBox.checked ? null : maxMinute() };
    phase = 'start';
    hover = null;
    invalid = null;
    paint();
    sync();
  }

  const onApply = () => commit(draft, null);
  const onCancel = () => close();
  /** @param {Event} event */
  const onFieldChange = (event) => readFields(event.target);
  const fields = [fromField.date, fromField.time, toField.date, toField.time];

  trigger.addEventListener('click', onTrigger);
  presetBox.addEventListener('click', onPresetClick);
  months.addEventListener('click', onMonthsClick);
  months.addEventListener('mouseover', onMonthsOver);
  months.addEventListener('keydown', onMonthsKey);
  nowBox.addEventListener('change', onNow);
  apply.addEventListener('click', onApply);
  cancel.addEventListener('click', onCancel);
  for (const field of fields) {
    field.addEventListener('change', onFieldChange);
    field.addEventListener('keydown', onFieldKey);
  }

  renderTrigger();

  return {
    getValue,
    setValue(next) {
      value = parseValue(next);
      pressed = null;
      renderTrigger();
    },
    open,
    close,
    refresh: renderTrigger,
    destroy() {
      close();
      trigger.removeEventListener('click', onTrigger);
      pop.remove();
      trigger.removeAttribute('aria-haspopup');
      trigger.removeAttribute('aria-expanded');
    },
  };
}
