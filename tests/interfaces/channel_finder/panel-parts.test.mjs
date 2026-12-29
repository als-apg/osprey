// @ts-check
/**
 * The parts of a polled view (panel-parts.js): a part is rewritten only when
 * its content changed, and the focus stays on the same control.
 *   npx vitest run tests/interfaces/channel_finder/panel-parts.test.mjs
 */

import { beforeEach, describe, expect, test } from 'vitest';

import {
  controlSelector,
  writePart,
  writeState,
} from '../../../src/osprey/interfaces/channel_finder/static/js/panel-parts.js';

/** @type {HTMLElement} */
let part;

beforeEach(() => {
  part = document.createElement('div');
  document.body.replaceChildren(part);
});

/** @param {string} selector @returns {HTMLElement} */
const control = (selector) => /** @type {HTMLElement} */ (part.querySelector(selector));

describe('controlSelector', () => {
  test.each([
    ['a link, by its address', '<a href="?view=state&amp;a=1">x</a>', 'a'],
    ['a control, by its data attribute', '<button data-group="changed">x</button>', 'button'],
    ['a name with a colon and a space', '<button data-name="A:1 b">x</button>', 'button'],
  ])('finds %s', (_what, html, selector) => {
    part.innerHTML = `<button>other</button>${html}`;
    const wanted = /** @type {HTMLElement} */ (part.lastElementChild);
    expect(wanted.matches(selector)).toBe(true);
    expect(part.querySelector(controlSelector(wanted))).toBe(wanted);
  });

  test('tells two controls of one action apart by their id', () => {
    part.innerHTML =
      '<button data-action="menu" data-id="s1">x</button>' +
      '<button data-action="menu" data-id="s2">x</button>';
    const second = control('[data-id="s2"]');
    expect(part.querySelector(controlSelector(second))).toBe(second);
  });

  test('is empty for a control nothing names', () => {
    part.innerHTML = '<button>x</button>';
    expect(controlSelector(control('button'))).toBe('');
  });
});

describe('writePart', () => {
  test('leaves a part alone that already holds the markup', () => {
    writePart(part, '<p>one</p>');
    const node = part.firstElementChild;
    writePart(part, '<p>one</p>');
    expect(part.firstElementChild).toBe(node);
    writePart(part, '<p>two</p>');
    expect(part.innerHTML).toBe('<p>two</p>');
  });

  test('keeps the focus on the same control in new markup', () => {
    writePart(part, '<button data-group="a">a</button><button data-group="b">b</button>');
    control('[data-group="b"]').focus();
    writePart(part, '<button data-group="a">a 1</button><button data-group="b">b 1</button>');
    expect(document.activeElement).toBe(control('[data-group="b"]'));
    expect(document.activeElement?.textContent).toBe('b 1');
  });

  test('moves the focus to the first button when the control is gone', () => {
    writePart(part, '<button data-group="a">a</button><button data-group="b">b</button>');
    control('[data-group="b"]').focus();
    writePart(part, '<button data-group="a">a</button>');
    expect(document.activeElement).toBe(control('[data-group="a"]'));
  });

  test('does not take the focus from outside the part', () => {
    const outside = document.createElement('input');
    document.body.append(outside);
    outside.focus();
    writePart(part, '<button data-group="a">a</button>');
    expect(document.activeElement).toBe(outside);
  });
});

describe('writeState', () => {
  test('writes a state once and again only when it says something else', () => {
    writeState(part, { icon: 'info', message: 'No saved states' });
    const node = part.firstElementChild;
    expect(part.textContent).toContain('No saved states');
    writeState(part, { icon: 'info', message: 'No saved states' });
    expect(part.firstElementChild).toBe(node);
    writeState(part, { icon: 'info', message: 'No list' });
    expect(part.textContent).toContain('No list');
  });

  test('is replaced by markup written after it', () => {
    writeState(part, { icon: 'info', message: 'No saved states' });
    writePart(part, '<p>one</p>');
    expect(part.innerHTML).toBe('<p>one</p>');
  });
});
