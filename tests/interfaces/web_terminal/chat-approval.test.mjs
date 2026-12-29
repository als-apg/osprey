// @ts-check
/**
 * Unit tests for the approval card (chat-approval.js):
 *   npx vitest run tests/interfaces/web_terminal/chat-approval.test.mjs
 *
 * The card names the machine a write lands on, from the frame's `target`
 * (C-FRAME), with the same `data-target-kind` the chip sets; the stylesheet
 * owns the colour, so these tests assert the attribute and the words only.
 *
 * The card is answered by its buttons alone: Enter on the card or on its text
 * answers nothing, whatever the card asks for.
 */

import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, test, expect, vi } from 'vitest';

import { createApprovalCard } from '../../../src/osprey/interfaces/web_terminal/static/js/chat-approval.js';

/**
 * A tool-kind permission request, as the operator session sends it.
 * @param {Record<string, unknown>} [extra]
 */
const ask = (extra = {}) => ({
  type: 'permission_request',
  request_id: 'req-1',
  kind: 'tool',
  tool_name: 'Write channel',
  tool_name_raw: 'mcp__controls__channel_write',
  tool_use_id: 'tu-1',
  input: { channel: 'SR:DCCT', value: 1 },
  reason: null,
  can_allow_session: false,
  ...extra,
});

const hooks = () => ({ answer: vi.fn(async () => ({})), onSettled: vi.fn() });

/** @param {HTMLElement} el */
const targetLine = (el) => /** @type {HTMLElement | null} */ (el.querySelector('.op-card-target'));

test.each([
  ['real', 'live', 'Live — writes move hardware'],
  ['rehearsal', 'standin', 'Rehearsal — nothing moves'],
  ['virtual', 'va', 'Virtual — nothing moves'],
])('a %s write names its machine and kind', (kind, key, words) => {
  const card = createApprovalCard(
    ask({ target: { key, target_kind: kind, kind_words: words } }),
    hooks()
  );
  const line = targetLine(card.el);
  expect(line).not.toBeNull();
  expect(line?.dataset.targetKind).toBe(kind);
  expect(line?.textContent).toContain(key);
  expect(line?.textContent).toContain(words);
});

test('a call that writes nothing carries no target line', () => {
  const card = createApprovalCard(ask({ target: null }), hooks());
  expect(targetLine(card.el)).toBeNull();
  expect(card.el.querySelector('[data-target-kind]')).toBeNull();
});

test('a request without a target field carries no target line', () => {
  const card = createApprovalCard(ask(), hooks());
  expect(targetLine(card.el)).toBeNull();
});

test('an unknown kind reads as the real machine, words and all', () => {
  const card = createApprovalCard(
    ask({ target: { key: 'odd', target_kind: 'bogus', kind_words: 'Rehearsal — nothing moves' } }),
    hooks()
  );
  const line = targetLine(card.el);
  expect(line?.dataset.targetKind).toBe('real');
  expect(line?.textContent).toContain('Live — writes move hardware');
  expect(line?.textContent).not.toContain('nothing moves');
});

test('markup in the approval text is shown as text, escaped or not', () => {
  const reason = 'M1: 1.0 -> 2.0\n<img src=x onerror=alert(1)>\n&lt;b>bold&lt;/b>';
  const card = createApprovalCard(ask({ reason }), hooks());
  const text = card.el.querySelector('.op-card-reason');
  expect(text?.textContent).toBe(reason);
  expect(text?.childElementCount).toBe(0);
  expect(card.el.querySelector('img, b')).toBeNull();
});

test('the target line sits after the reason, before the summary', () => {
  const card = createApprovalCard(
    ask({
      reason: 'Needs a write',
      target: {
        key: 'standin',
        target_kind: 'rehearsal',
        kind_words: 'Rehearsal — nothing moves',
      },
    }),
    hooks()
  );
  const body = /** @type {HTMLElement} */ (card.el.querySelector('.op-card-body'));
  const order = [...body.children].map((c) => c.className.split(' ')[0]);
  expect(order.indexOf('op-card-reason')).toBeLessThan(order.indexOf('op-card-target'));
  expect(order.indexOf('op-card-target')).toBeLessThan(order.indexOf('op-card-summary'));
});

test('the approval text keeps its lines, or a listed write reads as one paragraph', () => {
  const reason = 'Put back:\ninput.values (2):\n  - name: M1\n  - name: M2';
  const card = createApprovalCard(ask({ reason }), hooks());
  expect(card.el.querySelector('.op-card-reason')?.textContent).toBe(reason);

  const css = readFileSync(
    join(
      import.meta.dirname,
      '../../../src/osprey/interfaces/web_terminal/static/css/operator.css'
    ),
    'utf8'
  );
  expect(css).toMatch(/\.op-card-reason \{[^}]*white-space: pre-wrap;/);
});

test('a plan card carries no target line', () => {
  const card = createApprovalCard(
    ask({
      kind: 'plan',
      input: { plan: 'do it' },
      target: {
        key: 'live',
        target_kind: 'real',
        kind_words: 'Live — writes move hardware',
      },
    }),
    hooks()
  );
  expect(targetLine(card.el)).toBeNull();
});

test('the allow-for-session control is unchanged by a target', () => {
  const target = {
    key: 'standin',
    target_kind: 'rehearsal',
    kind_words: 'Rehearsal — nothing moves',
  };
  const labels = (/** @type {HTMLElement} */ el) =>
    [...el.querySelectorAll('.op-card-actions button')].map((b) => b.textContent);
  expect(labels(createApprovalCard(ask({ target, can_allow_session: true }), hooks()).el)).toEqual([
    'Deny',
    'Allow for this session',
    'Allow',
  ]);
  expect(labels(createApprovalCard(ask({ target }), hooks()).el)).toEqual(['Deny', 'Allow']);
  // A declared group of tools is named on the control that allows all of it.
  expect(
    labels(
      createApprovalCard(
        ask({ can_allow_session: true, session_allow_label: 'draft edits' }),
        hooks()
      ).el
    )
  ).toEqual(['Deny', 'Allow draft edits for this session', 'Allow']);
});

test('allowing a rehearsal write posts the plain answer', async () => {
  const h = hooks();
  const card = createApprovalCard(
    ask({
      target: {
        key: 'standin',
        target_kind: 'rehearsal',
        kind_words: 'Rehearsal — nothing moves',
      },
    }),
    h
  );
  /** @type {HTMLButtonElement} */ (card.el.querySelector('.op-btn-primary')).click();
  await vi.waitFor(() => expect(h.onSettled).toHaveBeenCalled());
  expect(h.answer).toHaveBeenCalledWith({ allow: true });
});

// ---- Enter answers only from a button ---- //

const plan = () => ask({ kind: 'plan', tool_name: 'ExitPlanMode', input: { plan: 'do it' } });

/**
 * What a browser does for a keypress on a focused element: the keydown goes to
 * the element and bubbles, and a button that is not prevented from doing so is
 * clicked by Enter.
 * @param {Element | null} el
 * @param {string} key
 */
function press(el, key) {
  if (!(el instanceof HTMLElement)) throw new Error('nothing to press the key on');
  const event = new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true });
  el.dispatchEvent(event);
  if (!event.defaultPrevented && key === 'Enter' && el instanceof HTMLButtonElement) el.click();
}

/** Let an answer in flight settle, so one that was sent has reached the hook. */
const settled = () => new Promise((resolve) => setTimeout(resolve, 0));

describe.each([
  ['a tool card', ask, '.op-card-input'],
  ['a plan card', plan, '.op-card-plan'],
])('%s', (_name, request, textSel) => {
  test.each([
    ['the card', (/** @type {HTMLElement} */ el) => el],
    ['its text', (/** @type {HTMLElement} */ el) => el.querySelector(textSel)],
    ['its title', (/** @type {HTMLElement} */ el) => el.querySelector('.op-card-title')],
  ])('Enter on %s answers nothing', async (_where, pick) => {
    const h = hooks();
    const card = createApprovalCard(request(), h);
    document.body.append(card.el);
    press(pick(card.el), 'Enter');
    await settled();
    expect(h.answer).not.toHaveBeenCalled();
    expect(card.pending).toBe(true);
    expect(card.el.dataset.state).toBe('pending');
    card.el.remove();
  });

  test('Enter on the focused allow button allows', async () => {
    const h = hooks();
    const card = createApprovalCard(request(), h);
    document.body.append(card.el);
    const allow = /** @type {HTMLButtonElement} */ (card.el.querySelector('.op-btn-primary'));
    allow.focus();
    press(allow, 'Enter');
    await vi.waitFor(() => expect(h.onSettled).toHaveBeenCalled());
    expect(h.answer).toHaveBeenCalledTimes(1);
    expect(h.answer).toHaveBeenCalledWith({ allow: true });
    card.el.remove();
  });

  test('Escape on the card still denies', async () => {
    const h = hooks();
    const card = createApprovalCard(request(), h);
    press(card.el, 'Escape');
    await vi.waitFor(() => expect(h.onSettled).toHaveBeenCalled());
    expect(h.answer).toHaveBeenCalledWith({ allow: false });
  });

  test('the card holds focus only when given it, and no button asks for it', () => {
    const card = createApprovalCard(request(), hooks());
    document.body.append(card.el);
    expect(card.el.tabIndex).toBe(-1);
    expect(card.el.contains(document.activeElement)).toBe(false);
    expect(card.el.querySelector('[autofocus]')).toBeNull();
    card.el.remove();
  });
});
