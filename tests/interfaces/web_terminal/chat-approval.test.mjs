// @ts-check
/**
 * Unit tests for the approval card (chat-approval.js):
 *   npx vitest run tests/interfaces/web_terminal/chat-approval.test.mjs
 *
 * The card names the machine a write lands on, from the frame's `target`
 * (C-FRAME), with the same `data-target-kind` the chip sets; the stylesheet
 * owns the colour, so these tests assert the attribute and the words only.
 */

import { test, expect, vi } from 'vitest';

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
  ['simulator', 'va', 'Simulator — nothing moves'],
])('a %s write names its machine and kind', (kind, key, words) => {
  const card = createApprovalCard(
    ask({ target: { key, machine_kind: kind, kind_words: words } }),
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
    ask({ target: { key: 'odd', machine_kind: 'bogus', kind_words: 'Rehearsal — nothing moves' } }),
    hooks()
  );
  const line = targetLine(card.el);
  expect(line?.dataset.targetKind).toBe('real');
  expect(line?.textContent).toContain('Live — writes move hardware');
  expect(line?.textContent).not.toContain('nothing moves');
});

test('the target line sits after the reason, before the summary', () => {
  const card = createApprovalCard(
    ask({
      reason: 'Needs a write',
      target: {
        key: 'standin',
        machine_kind: 'rehearsal',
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

test('a plan card carries no target line', () => {
  const card = createApprovalCard(
    ask({
      kind: 'plan',
      input: { plan: 'do it' },
      target: {
        key: 'live',
        machine_kind: 'real',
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
    machine_kind: 'rehearsal',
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
        machine_kind: 'rehearsal',
        kind_words: 'Rehearsal — nothing moves',
      },
    }),
    h
  );
  /** @type {HTMLButtonElement} */ (card.el.querySelector('.op-btn-primary')).click();
  await vi.waitFor(() => expect(h.onSettled).toHaveBeenCalled());
  expect(h.answer).toHaveBeenCalledWith({ allow: true });
});

/** A filing call's request, as the approval hook hands it on. */
const filing = (extra = {}) =>
  ask({
    tool_name: 'Request File',
    tool_name_raw: 'mcp__osprey_workspace__request_file',
    input: {
      kind: 'machine_data',
      title: 'Raise the HCM02 limit to 14 A',
      text: 'Orbit bump study on Friday.\nNo write was attempted.',
      subject_key: 'SR:MAG:HCM:02:CURRENT:SP',
      facts: { asked_value: 14, current_max: 12 },
      approved_request_sha256: 'e524b5dc',
    },
    ...extra,
  });

test('a filing call shows the whole request, open, in the dialog words', () => {
  const { el } = createApprovalCard(filing(), hooks());
  expect(el.querySelector('.op-card-title')?.textContent).toBe('File this request for you?');
  const rows = [...el.querySelectorAll('.op-card-request dt')].map((dt) => [
    dt.textContent,
    dt.nextElementSibling?.textContent,
  ]);
  expect(rows).toEqual([
    ['Kind', 'Machine data'],
    ['Title', 'Raise the HCM02 limit to 14 A'],
    ['Text', 'Orbit bump study on Friday.\nNo write was attempted.'],
    ['About', 'SR:MAG:HCM:02:CURRENT:SP'],
    ['Asked value', '14'],
    ['Current max', '12'],
  ]);
  // Nothing of the request waits behind a toggle, and the digest is not shown.
  expect(el.querySelector('.op-card-toggle')).toBeNull();
  expect(el.querySelector('.op-card-detail')).toBeNull();
  expect(el.textContent).not.toContain('e524b5dc');
  expect(el.textContent).toContain('deployment admins');
  expect([...el.querySelectorAll('.op-card-actions button')].map((b) => b.textContent)).toEqual([
    'Do not file',
    'File request',
  ]);
});

test('a filing call shows its subject and refusal codes in plain words', () => {
  const { el } = createApprovalCard(
    filing({
      input: {
        kind: 'access',
        title: 'Write access for this login',
        subject_key: 'write_access',
        facts: { reason: 'tier_never', violation_type: 'MAX_EXCEEDED' },
      },
    }),
    hooks()
  );
  const rows = [...el.querySelectorAll('.op-card-request dt')].map((dt) => [
    dt.textContent,
    dt.nextElementSibling?.textContent,
  ]);
  // The server titles write access by the login: the call's title is not shown.
  expect(rows).toEqual([
    ['Kind', 'Access'],
    ['About', 'Write access'],
    ['Refused because', 'Write tier of the login allows no writes'],
    ['Refused because', 'Above the upper limit'],
  ]);
  expect(el.textContent).not.toContain('write_access');
  expect(el.textContent).not.toContain('tier_never');
});

test('a filing call with no text, subject or facts shows its kind and title', () => {
  const { el } = createApprovalCard(
    filing({ input: { kind: 'problem', title: 'Archiver panel is empty', text: '', facts: null } }),
    hooks()
  );
  expect([...el.querySelectorAll('.op-card-request dt')].map((dt) => dt.textContent)).toEqual([
    'Kind',
    'Title',
  ]);
});

test('confirming a filing call posts the plain answer', async () => {
  const h = hooks();
  const card = createApprovalCard(filing(), h);
  /** @type {HTMLButtonElement} */ (card.el.querySelector('.op-btn-primary')).click();
  await vi.waitFor(() => expect(h.onSettled).toHaveBeenCalled());
  expect(h.answer).toHaveBeenCalledWith({ allow: true });
});

test.each([
  [
    'a tool of another server with the same short name',
    { tool_name_raw: 'mcp__other__request_file' },
  ],
  ['the bare short name', { tool_name_raw: 'request_file' }],
  [
    'a filing whose input carries a field the request view would not show',
    { input: { kind: 'problem', title: 'Archiver panel is empty', route: 'elsewhere' } },
  ],
  ['a filing whose input is not an object', { input: null }],
  [
    'a filing whose facts are not a name-value map',
    { input: { kind: 'problem', title: 'Archiver panel is empty', facts: 'unlisted text' } },
  ],
  [
    'a filing whose text is not text',
    { input: { kind: 'problem', title: 'Archiver panel is empty', text: { more: 'unlisted' } } },
  ],
])('%s keeps the plain card, every field listed', (_name, extra) => {
  const { el } = createApprovalCard(filing(extra), hooks());
  expect(el.querySelector('.op-card-request')).toBeNull();
  expect(el.querySelector('.op-card-title')?.textContent).toBe('Allow Request File?');
  expect([...el.querySelectorAll('.op-card-actions button')].map((b) => b.textContent)).toEqual([
    'Deny',
    'Allow',
  ]);
});

test('an unshown field of a filing is listed on the plain card', () => {
  const { el } = createApprovalCard(
    filing({ input: { kind: 'problem', title: 'Archiver panel is empty', route: 'elsewhere' } }),
    hooks()
  );
  expect(el.querySelector('.op-card-detail')?.textContent).toContain('elsewhere');
});
