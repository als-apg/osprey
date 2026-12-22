// @ts-check
/**
 * The DOM of components/range-picker.js: the popover's fixed parts and the
 * two month grids, built here so the picker file holds the interaction alone.
 * Every label comes from range-picker-clock.js, which renders through
 * facility-time.js.
 *
 * @module components/range-picker-view
 */

import {
  formatDay,
  monthStart,
  weekdayColumn,
} from '/design-system/js/components/range-picker-clock.js';

/**
 * @param {Document} doc
 * @param {string} tag
 * @param {string} [className]
 * @param {string} [text]
 * @returns {HTMLElement}
 */
export function make(doc, tag, className, text) {
  const node = doc.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

/**
 * @typedef {object} EndField
 * @property {HTMLElement} field  The `.osprey-field` that holds the pair.
 * @property {HTMLInputElement} date  `YYYY-MM-DD`
 * @property {HTMLInputElement} time  `HH:MM`
 */

/**
 * A From or To field: a date box and a time box under one name.
 * @param {Document} doc
 * @param {string} name
 * @returns {EndField}
 */
function endField(doc, name) {
  const field = make(doc, 'div', 'osprey-field');
  const label = make(doc, 'div', 'osprey-field-label');
  label.append(make(doc, 'span', 'osprey-field-name', name));
  const when = make(doc, 'span', 'osprey-range-when');
  const date = /** @type {HTMLInputElement} */ (
    make(doc, 'input', 'osprey-field-input osprey-range-date')
  );
  const time = /** @type {HTMLInputElement} */ (
    make(doc, 'input', 'osprey-field-input osprey-range-time')
  );
  date.placeholder = 'YYYY-MM-DD';
  time.placeholder = 'HH:MM';
  date.setAttribute('aria-label', `${name} date`);
  time.setAttribute('aria-label', `${name} time`);
  for (const input of [date, time]) {
    input.spellcheck = false;
    input.autocomplete = 'off';
  }
  when.append(date, time);
  field.append(label, when);
  return { field, date, time };
}

/**
 * Build the hidden popover at the end of `doc.body`: presets, the step line,
 * an empty months box, the From / To foot and the zone line.
 * @param {Document} doc
 * @param {{ label: string }[]} presets
 * @param {boolean} live  Whether the end may follow the clock (the "now" box).
 */
export function buildPopover(doc, presets, live) {
  const pop = make(doc, 'div', 'osprey-popover osprey-range');
  pop.setAttribute('role', 'dialog');
  pop.setAttribute('aria-label', 'Choose the time window');
  pop.hidden = true;

  const presetBox = make(doc, 'div', 'osprey-range-presets');
  presetBox.setAttribute('role', 'group');
  presetBox.setAttribute('aria-label', 'Quick windows');
  presetBox.append(make(doc, 'div', 'osprey-popover-title', 'Quick'));
  const presetButtons = presets.map((preset, index) => {
    const button = /** @type {HTMLButtonElement} */ (
      make(doc, 'button', 'osprey-popover-item', preset.label)
    );
    button.type = 'button';
    button.dataset.preset = String(index);
    presetBox.append(button);
    return button;
  });
  presetBox.hidden = presets.length === 0;

  const body = make(doc, 'div', 'osprey-range-body');
  const step = make(doc, 'div', 'osprey-range-step');
  step.setAttribute('aria-live', 'polite');
  const months = make(doc, 'div', 'osprey-range-months');
  body.append(step, months);

  const fromField = endField(doc, 'From');
  const toField = endField(doc, 'To');
  const nowLabel = make(doc, 'label', 'osprey-range-now');
  const nowBox = /** @type {HTMLInputElement} */ (make(doc, 'input'));
  nowBox.type = 'checkbox';
  nowLabel.append(nowBox, doc.createTextNode(' now'));
  nowLabel.hidden = !live;
  const summary = make(doc, 'div', 'osprey-range-summary');
  const actions = make(doc, 'div', 'osprey-range-actions');
  const cancel = /** @type {HTMLButtonElement} */ (make(doc, 'button', 'osprey-btn', 'Cancel'));
  const apply = /** @type {HTMLButtonElement} */ (
    make(doc, 'button', 'osprey-btn primary', 'Apply')
  );
  cancel.type = apply.type = 'button';
  actions.append(cancel, apply);
  const foot = make(doc, 'div', 'osprey-range-foot');
  const arrow = make(doc, 'span', 'osprey-range-arrow', '→');
  foot.append(fromField.field, arrow, toField.field, nowLabel, summary, actions);
  const zoneLine = make(doc, 'div', 'osprey-range-zone');
  const main = make(doc, 'div', 'osprey-range-main');
  main.append(body, foot, zoneLine);
  pop.append(presetBox, main);
  doc.body.append(pop);
  return {
    pop,
    presetBox,
    presetButtons,
    step,
    months,
    fromField,
    toField,
    nowBox,
    summary,
    cancel,
    apply,
    zoneLine,
  };
}

/**
 * The step line: what the next day click does.
 * @param {Document} doc
 * @param {'start' | 'end'} phase
 * @returns {Node[]}
 */
export function stepText(doc, phase) {
  return phase === 'start'
    ? [
        doc.createTextNode('Click the '),
        make(doc, 'b', undefined, 'first'),
        doc.createTextNode(' day of the window.'),
      ]
    : [
        doc.createTextNode('Now click the '),
        make(doc, 'b', undefined, 'last'),
        doc.createTextNode(' day, or an earlier one to start again.'),
      ];
}

/**
 * Fill *months* with the month before *view* and *view*, Monday first. Each
 * day is a `.osprey-range-day` button with `data-day` (days from 1970-01-01);
 * the caller paints the window and the disabled days on them.
 * @param {HTMLElement} months
 * @param {number} view  The right-hand month, as year × 12 + month index.
 * @param {number} top  The last month the later-month button may reach.
 * @param {number} today  Today's day number on the facility clock.
 */
export function renderMonths(months, view, top, today) {
  const doc = months.ownerDocument;
  /** @param {-1 | 1} delta */
  const nav = (delta) => {
    const button = /** @type {HTMLButtonElement} */ (make(doc, 'button', 'osprey-icon-btn'));
    button.type = 'button';
    button.dataset.nav = String(delta);
    button.setAttribute('aria-label', delta < 0 ? 'Earlier month' : 'Later month');
    button.append(make(doc, 'span', delta < 0 ? 'osprey-chev left' : 'osprey-chev'));
    button.disabled = delta > 0 && view >= top;
    return button;
  };
  const spacer = () => make(doc, 'span', 'osprey-range-nav-spacer');
  months.replaceChildren();
  for (const month of [view - 1, view]) {
    const first = monthStart(month);
    const head = make(doc, 'div', 'osprey-range-month-head');
    const name = formatDay(first, { month: 'long', year: 'numeric' });
    head.append(
      month < view ? nav(-1) : spacer(),
      make(doc, 'span', 'osprey-range-month-name', name),
      month === view ? nav(1) : spacer()
    );
    const grid = make(doc, 'div', 'osprey-range-grid');
    // 1970-01-05 was a Monday: name the columns from that week.
    for (let column = 0; column < 7; column++) {
      const dow = make(
        doc,
        'span',
        'osprey-range-dow',
        formatDay(4 + column, { weekday: 'short' })
      );
      dow.setAttribute('aria-hidden', 'true');
      grid.append(dow);
    }
    for (let i = 0; i < weekdayColumn(first); i++)
      grid.append(make(doc, 'span', 'osprey-range-blank'));
    for (let day = first; day < monthStart(month + 1); day++) {
      const button = /** @type {HTMLButtonElement} */ (make(doc, 'button', 'osprey-range-day'));
      button.type = 'button';
      button.dataset.day = String(day);
      button.append(make(doc, 'span', undefined, String(day - first + 1)));
      const label = formatDay(day, {
        weekday: 'long',
        year: 'numeric',
        month: 'long',
        day: 'numeric',
      });
      button.setAttribute('aria-label', label);
      if (day === today) {
        button.classList.add('is-today');
        button.setAttribute('aria-current', 'date');
      }
      grid.append(button);
    }
    const box = make(doc, 'div', 'osprey-range-month');
    box.append(head, grid);
    months.append(box);
  }
}
