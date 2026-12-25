/**
 * Unit tests for the parts the panel's forms and dialogs are built from
 * (form-parts.js): a field shows the reasons it was refused for; a segmented
 * control reports the value picked; a redraw keeps the focus.
 */

import { describe, expect, test, vi } from 'vitest';

import {
  button,
  field,
  issueLine,
  redraw,
  seg,
} from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/form-parts.js';
import { h } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/hyperscript.js';

/** @param {ParentNode} root @param {string} id */
const click = (root, id) => /** @type {HTMLElement} */ (root.querySelector(`#${id}`)).click();

describe('a field', () => {
  test('shows one line per reason a save was refused for it, and none without one', () => {
    const control = h('input');
    const plain = field('Iterations', control, { key: 'iterations' });
    expect(plain.contains(control)).toBe(true);
    expect(plain.querySelectorAll('.opt-field-issue')).toHaveLength(0);
    expect(plain.classList.contains('is-err')).toBe(false);

    const refused = field('Iterations', h('input'), { key: 'iterations', issues: ['a', 'b'] });
    expect(Array.from(refused.querySelectorAll('.opt-field-issue'), (n) => n.textContent)).toEqual([
      'a',
      'b',
    ]);
    expect(refused.classList.contains('is-err')).toBe(true);
    expect(issueLine('c').textContent).toBe('c');
  });

  test('leaves out a unit, an identifier or a help that is null', () => {
    const bare = field('Method', h('select'), { key: 'method' });
    expect(bare.querySelector('.osprey-field-unit')).toBeNull();
    expect(bare.querySelector('.opt-raw')).toBeNull();
    expect(bare.querySelector('[data-tip-detail]')).toBeNull();

    const full = field('Method', h('select'), {
      key: 'method',
      unit: 'steps',
      raw: 'random',
      help: 'Why it matters',
    });
    expect(full.querySelector('.osprey-field-unit')?.textContent).toBe('steps');
    expect(full.querySelector('.opt-raw')?.textContent).toBe('random');
    expect(full.querySelector('[data-tip-detail]')?.getAttribute('data-tip-detail')).toBe(
      'Why it matters'
    );
  });
});

describe('a segmented control', () => {
  /** @param {HTMLElement} el */
  const pressed = (el) =>
    Array.from(el.querySelectorAll('[aria-pressed="true"]'), (b) => b.getAttribute('data-value'));

  test('reports the option picked and presses it; the pressed one reports nothing', () => {
    const onChange = vi.fn();
    const el = seg(
      'opt-x',
      [
        ['a', 'A'],
        ['b', 'B'],
      ],
      'a',
      onChange,
      { label: 'X' }
    );
    expect(pressed(el)).toEqual(['a']);
    click(el, 'opt-x-a');
    expect(onChange).not.toHaveBeenCalled();
    click(el, 'opt-x-b');
    expect(onChange).toHaveBeenCalledTimes(1);
    expect(onChange.mock.calls[0][0]).toBe('b');
    expect(pressed(el)).toEqual(['b']);
  });

  test('with an empty value presses none, unless one option is the empty one', () => {
    /** @type {[string, string][]} */
    const targets = [
      ['va', 'Virtual'],
      ['standin', 'Rehearsal'],
    ];
    expect(pressed(seg('opt-t', targets, '', vi.fn(), { label: 'T' }))).toEqual([]);

    /** @type {[string, string][]} */
    const directions = [
      ['', 'Its own'],
      ['MAXIMIZE', 'Maximize'],
    ];
    expect(pressed(seg('opt-d', directions, '', vi.fn(), { label: 'D' }))).toEqual(['']);
    const onChange = vi.fn();
    const el = seg('opt-e', directions, 'MAXIMIZE', onChange, { label: 'E' });
    click(el, 'opt-e-default');
    expect(onChange.mock.calls[0][0]).toBe('');
  });
});

describe('a redraw', () => {
  const at = (/** @type {string} */ id) => /** @type {HTMLElement} */ (document.getElementById(id));

  test('keeps the focus on the control that had it', () => {
    const host = document.body.appendChild(document.createElement('div'));
    const one = () => button('one', 'One', () => {});
    redraw(host, one());
    const before = at('one');
    before.focus();
    redraw(
      host,
      null,
      button('two', 'Two', () => {}),
      one()
    );
    expect(at('one')).not.toBe(before);
    expect(document.activeElement).toBe(at('one'));
  });

  test('does not take the focus from a control elsewhere', () => {
    const host = document.body.appendChild(document.createElement('div'));
    const other = document.body.appendChild(button('other', 'Other', () => {}));
    other.focus();
    redraw(
      host,
      button('one', 'One', () => {})
    );
    expect(document.activeElement).toBe(other);
  });
});
