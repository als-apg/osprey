// @ts-check
/**
 * Unit tests for chat-scroll.js — where the operator chat's log stands:
 *   ./node_modules/.bin/vitest run tests/interfaces/web_terminal/chat-scroll.test.mjs
 *
 * happy-dom lays nothing out, so the log here is given a layout: a 300px window
 * over a column of blocks whose heights the test sets.
 */

import { beforeEach, describe, expect, test } from 'vitest';

import { createLogScroll } from '../../../src/osprey/interfaces/web_terminal/static/js/chat-scroll.js';

const VIEW = 300;

/** @type {HTMLElement} */
let log;
/** @type {ReturnType<typeof createLogScroll>} */
let scroll;
/** The height of the log's window; 0 while its pane is closed. */
let view = VIEW;

const heightOf = (/** @type {Element} */ el) => Number(/** @type {HTMLElement} */ (el).dataset.h);
const total = () => [...log.children].reduce((sum, el) => sum + heightOf(el), 0);

/** A block's top, from the top of the log's window. */
const topOf = (/** @type {Element} */ el) => el.getBoundingClientRect().top;

/**
 * A block of the log, *height* px tall.
 * @param {number} height
 * @param {string} [state] - the `data-state` of a card; no card without it
 */
function block(height, state) {
  const el = document.createElement('div');
  el.dataset.h = String(height);
  if (state) {
    el.className = 'op-card';
    el.dataset.state = state;
  }
  el.getBoundingClientRect = () => {
    const all = [...log.children];
    const above = all.slice(0, all.indexOf(el)).reduce((sum, e) => sum + heightOf(e), 0);
    return /** @type {DOMRect} */ ({ top: above - log.scrollTop });
  };
  return el;
}

const atEnd = () => log.scrollTop === total() - VIEW;

beforeEach(() => {
  view = VIEW;
  log = document.createElement('div');
  document.body.replaceChildren(log);
  let top = 0;
  const clamp = (/** @type {number} */ value) => Math.max(0, Math.min(value, total() - view));
  Object.defineProperties(log, {
    clientHeight: { get: () => view },
    scrollHeight: { get: total },
    scrollTop: {
      get: () => (top = clamp(top)),
      set: (value) => {
        if (view) top = clamp(value);
      },
    },
  });
  log.append(block(1000));
  scroll = createLogScroll(log);
  scroll.toEnd();
});

describe('text', () => {
  test('a log at its end stays at its end, however much a draw adds', () => {
    scroll.keep(() => log.append(block(500)));
    expect(atEnd()).toBe(true);
  });

  test('a log scrolled up to read stays where it is', () => {
    log.scrollTop = 200;
    scroll.keep(() => log.append(block(500)));
    expect(log.scrollTop).toBe(200);
  });
});

describe('a card that waits for an answer', () => {
  test('a card that fits is shown whole, with the log at its end', () => {
    const card = block(120, 'pending');
    scroll.keep(() => log.append(card));
    expect(atEnd()).toBe(true);
    expect(topOf(card)).toBe(180);
  });

  test('a card taller than the window is shown from its top', () => {
    const card = block(900, 'pending');
    scroll.keep(() => log.append(card, block(30)));
    expect(topOf(card)).toBe(0);
  });

  test('a card is brought into view for an operator who had scrolled up', () => {
    log.scrollTop = 200;
    const card = block(900, 'pending');
    scroll.keep(() => log.append(card));
    expect(topOf(card)).toBe(0);
  });

  test('what is drawn while it waits moves neither the card nor an operator reading it', () => {
    const card = block(120, 'pending');
    scroll.keep(() => log.append(card));
    scroll.keep(() => log.append(block(500)));
    expect(topOf(card)).toBe(180);

    log.scrollTop = 100;
    scroll.keep(() => log.append(block(500)));
    expect(log.scrollTop).toBe(100);
  });

  test('a second card leaves the first in place, and is shown once the first is answered', () => {
    const first = block(120, 'pending');
    const second = block(900, 'pending');
    scroll.keep(() => log.append(first));
    scroll.keep(() => log.append(second));
    expect(topOf(first)).toBe(180);

    first.dataset.state = 'sending';
    scroll.keep(() => {});
    expect(topOf(first)).toBe(180);

    first.remove();
    scroll.keep(() => {});
    expect(topOf(second)).toBe(0);
  });

  test('the log follows again once the card is answered', () => {
    const card = block(900, 'pending');
    scroll.keep(() => log.append(card));
    card.dataset.h = '30';
    card.dataset.state = 'allowed';
    scroll.keep(() => log.append(block(500)));
    expect(atEnd()).toBe(true);
  });

  test('a pane that was closed shows the waiting card again once it is open', () => {
    const card = block(900, 'pending');
    scroll.keep(() => log.append(card));
    view = 0;
    scroll.keep(() => {});
    view = VIEW;
    log.scrollTop = 0;
    scroll.keep(() => {});
    expect(topOf(card)).toBe(0);
  });
});
