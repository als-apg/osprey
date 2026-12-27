// @ts-check
/**
 * The parts the forms and dialogs of the panel are built from: a field with
 * the reasons it was refused for, a segmented control, a button, a banner.
 * They know no form and no state, so any module can use them.
 *
 * @module form-parts
 */

import { icon } from '/design-system/js/icons.js';
import { wireSegmented } from '/design-system/js/components/segmented.js';
import { h, replaceChildren } from './hyperscript.js';

/**
 * One reason a save was refused, under the field it names.
 *
 * @param {string} text
 * @returns {HTMLElement}
 */
export function issueLine(text) {
  return h(
    'span',
    { class: 'opt-flag is-err opt-field-issue' },
    icon('triangle-alert', { size: 12 }),
    text
  );
}

/**
 * A field: its label line, its control, its identifier line and the reasons
 * a save was refused for it.
 *
 * @param {string} label
 * @param {Node} control
 * @param {{ key: string, unit?: string|null, raw?: string|null, help?: string|null,
 *   issues?: string[], wide?: boolean }} options
 */
export function field(
  label,
  control,
  { key, unit = null, raw = null, help = null, issues = [], wide = false }
) {
  return h(
    'div',
    {
      class: `osprey-field${wide ? ' wide' : ''}${issues.length ? ' is-err' : ''}`,
      'data-field': key,
    },
    h(
      'div',
      { class: 'osprey-field-label' },
      h('span', { class: 'osprey-field-name', text: label }),
      unit ? h('span', { class: 'osprey-field-unit', text: unit }) : null,
      help
        ? h(
            'span',
            {
              class: 'osprey-mini opt-help',
              tabindex: '0',
              'data-tip': label,
              'data-tip-detail': help,
            },
            icon('info')
          )
        : null
    ),
    control,
    raw ? h('span', { class: 'opt-raw', text: raw }) : null,
    ...issues.map(issueLine)
  );
}

/**
 * A segmented control.
 *
 * @param {string} id
 * @param {[string, string, string?][]} options  value, label, tooltip
 * @param {string} value  the pressed value ('' presses none unless an option is '')
 * @param {(value: string) => void} onChange
 * @param {{ label: string, block?: boolean }} props
 */
export function seg(id, options, value, onChange, { label, block = true }) {
  const el = h(
    'div',
    { class: `osprey-seg sm${block ? ' block' : ''}`, role: 'group', 'aria-label': label, id },
    ...options.map(([v, text, tip]) =>
      h('button', {
        type: 'button',
        id: `${id}-${v || 'default'}`,
        'data-value': v,
        'aria-pressed': v === value ? 'true' : 'false',
        title: tip || null,
        text,
      })
    )
  );
  wireSegmented(el, onChange);
  return el;
}

/**
 * @param {string} id
 * @param {string} text
 * @param {() => void} onclick
 * @param {{ kind?: string, disabled?: boolean, name?: string }} [options]  `name`: the accessible
 *   name, where the text alone does not say what the button acts on
 */
export function button(id, text, onclick, { kind = 'ghost sm', disabled = false, name } = {}) {
  const props = { type: 'button', class: `osprey-btn ${kind}`, id, text, onclick, disabled };
  return h('button', { ...props, 'aria-label': name });
}

/**
 * @param {string} tone  ok, warn or err
 * @param {string} kind  `data-notice`
 * @param {...(Node|string|null)} parts
 * @returns {HTMLElement}
 */
export function banner(tone, kind, ...parts) {
  return h(
    'div',
    {
      class: `osprey-banner osprey-banner--${tone}`,
      'data-notice': kind,
      role: tone === 'err' ? 'alert' : null,
    },
    h('span', { class: 'osprey-banner-text' }, ...parts)
  );
}

/**
 * Replace what `host` holds and keep the focus on the control that had it.
 *
 * @param {HTMLElement} host
 * @param {...(Node|null|false)} parts
 */
export function redraw(host, ...parts) {
  const active = /** @type {HTMLElement|null} */ (host.ownerDocument.activeElement);
  const id = active && host.contains(active) ? active.id : '';
  replaceChildren(host, ...parts);
  if (id) host.ownerDocument.getElementById(id)?.focus();
}
