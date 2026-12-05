/**
 * Unit tests for chat-tool-cards.js -- a refused tool call offers a request.
 *
 * The server adds a `request` member to a refusal whose remedy is a deployment
 * admin: `refusal.request = {kind, facts, subject_key}`, or null for nothing.
 * The refusal line keeps its phrase as written and, beside it, offers the
 * request; the offer opens the filing form prefilled with the kind, the facts
 * and the subject key. No offer shows while Requests are unavailable, and the
 * same frame replayed from a stored session offers the same request.
 *
 * happy-dom environment (configured globally in vitest.config.js):
 *   npx vitest run tests/interfaces/web_terminal/chat-tool-cards-request.test.mjs
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

const boot = vi.hoisted(() => ({
  available: true,
  /** @type {Set<(state: any) => void>} */
  listeners: new Set(),
}));
const form = vi.hoisted(() => ({ openRequestForm: vi.fn() }));

vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/requests-boot.js', () => ({
  requestsAvailable: () => boot.available,
  onRequestsChange: (/** @type {(state: any) => void} */ listener) => {
    boot.listeners.add(listener);
    return () => boot.listeners.delete(listener);
  },
}));
vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/requests-form.js', () => ({
  openRequestForm: form.openRequestForm,
  WRITE_ACCESS: 'write_access',
}));

const {
  refusalLine,
  REQUEST_ACCESS_LABEL,
  REQUEST_CHANNEL_LABEL,
  REQUEST_LIMIT_LABEL,
  OFFER_WHY_CHANNEL,
  OFFER_WHY_WRITE_ACCESS,
} = await import('../../../src/osprey/interfaces/web_terminal/static/js/chat-tool-cards.js');
const { createChatRenderer } =
  await import('../../../src/osprey/interfaces/web_terminal/static/js/chat-render.js');

/** Flip the availability export and tell its subscribers, as requests-boot does. */
function setAvailable(/** @type {boolean} */ available) {
  boot.available = available;
  for (const listener of [...boot.listeners]) listener({ available, count: 0, newest: null });
}

const TIER_NEVER =
  "Writes are refused because this login's write tier does not allow them; ask the deployment admin.";
const LIMITS = "Write refused. Channel 'SR01C:HCM2:SP' not in limits database.";

/** What the server offers on a write refused for the login's tier (origins.offer). */
const ACCESS_REQUEST = Object.freeze({
  kind: 'access',
  facts: {},
  subject_key: 'write_access',
});

const MACHINE_DATA_REQUEST = Object.freeze({
  kind: 'machine_data',
  facts: { channel: 'SR01C:HCM2:SP', attempted_value: 1.5, violation_type: 'UNLISTED_CHANNEL' },
  subject_key: 'SR01C:HCM2:SP',
});

/** A write call to the control system. */
const write = (/** @type {string} */ id) => ({
  type: 'tool_use',
  tool_use_id: id,
  tool_name: 'channel_write',
  tool_name_raw: 'mcp__controls__channel_write',
  input: { channel: 'SR01C:HCM2:SP', value: 1.5 },
});

/** The refusal frame of a call, with the server's `request` member. */
const refused = (
  /** @type {string} */ id,
  /** @type {string} */ reason,
  /** @type {string} */ phrase,
  /** @type {any} */ request
) => ({
  type: 'tool_result',
  tool_use_id: id,
  is_error: true,
  preview: phrase,
  truncated: false,
  refusal: { reason, phrase, request },
});

/** The phrase of a refusal line: its text without the offer. */
const phraseOf = (/** @type {HTMLElement} */ line) => {
  const copy = /** @type {HTMLElement} */ (line.cloneNode(true));
  copy.querySelector('.op-tool-refusal-offer')?.remove();
  return copy.textContent;
};

/** The offer button in `root`, or null. */
const offerIn = (/** @type {ParentNode} */ root) =>
  /** @type {HTMLButtonElement | null} */ (root.querySelector('.op-tool-refusal-offer button'));

/** Whether `el` is in view: neither it nor anything holding it is hidden. */
const visible = (/** @type {Element} */ el) => el.closest('[hidden]') === null;

/** @type {HTMLElement} */
let container;

beforeEach(() => {
  boot.available = true;
  form.openRequestForm.mockClear();
  container = document.createElement('div');
  document.body.appendChild(container);
});

afterEach(() => {
  container.remove();
});

describe('an Access offer', () => {
  test('a refusal that names the admin offers Access and keeps its phrase as written', () => {
    const line = /** @type {HTMLElement} */ (
      refusalLine(refused('w1', 'tier_never', TIER_NEVER, ACCESS_REQUEST))
    );
    container.append(line);

    expect(phraseOf(line)).toBe(TIER_NEVER);
    const button = /** @type {HTMLButtonElement} */ (offerIn(line));
    expect(button).not.toBeNull();
    expect(button.textContent).toBe(REQUEST_ACCESS_LABEL);
    expect(button.type).toBe('button');
    expect(visible(button)).toBe(true);
  });

  test('the offer opens the form for write access: the subject, no facts, no tool id', () => {
    const line = /** @type {HTMLElement} */ (
      refusalLine(refused('w1', 'tier_never', TIER_NEVER, ACCESS_REQUEST))
    );
    container.append(line);
    /** @type {HTMLButtonElement} */ (offerIn(line)).click();

    expect(form.openRequestForm).toHaveBeenCalledTimes(1);
    const [prefill] = form.openRequestForm.mock.calls[0];
    expect(prefill.kind).toBe('access');
    expect(prefill.facts).toEqual({});
    expect(prefill.subject_key).toBe('write_access');
    expect(prefill.origin).toBe('chip');
    // The form titles it with the login; nothing internal reaches the person.
    expect(prefill.title).toBe('');
    expect(line.textContent).toContain(OFFER_WHY_WRITE_ACCESS);
    expect(line.textContent).not.toMatch(/mcp__|tier_never/);
  });

  test('another access refusal keeps its own title and line', () => {
    const owner = {
      kind: 'access',
      facts: { tool: 'queue_add', reason: 'owner_unknown' },
      subject_key: 'queue_add:owner_unknown',
    };
    const line = /** @type {HTMLElement} */ (
      refusalLine(refused('w1', 'owner_unknown', TIER_NEVER, owner))
    );
    container.append(line);
    /** @type {HTMLButtonElement} */ (offerIn(line)).click();
    const [prefill] = form.openRequestForm.mock.calls[0];
    expect(prefill.subject_key).toBe('queue_add:owner_unknown');
    expect(prefill.title).toBe('Access to queue_add');
    expect(line.textContent).not.toContain(OFFER_WHY_WRITE_ACCESS);
  });
});

describe('a Machine data offer', () => {
  test('a write the limits database refused offers the channel, with channel and attempted value', () => {
    const r = createChatRenderer(container);
    r.handleEvent(write('w1'));
    r.handleEvent(refused('w1', 'limits_violation', LIMITS, MACHINE_DATA_REQUEST));

    const line = /** @type {HTMLElement} */ (container.querySelector('.op-tool-refusal'));
    expect(phraseOf(line)).toBe(LIMITS);
    const button = /** @type {HTMLButtonElement} */ (offerIn(container));
    expect(button.textContent).toBe(REQUEST_CHANNEL_LABEL);
    expect(visible(button)).toBe(true);
    // The offer says what an admin can do and what the request carries.
    expect(button.parentElement?.querySelector('.op-tool-refusal-why')?.textContent).toBe(
      OFFER_WHY_CHANNEL
    );

    button.click();
    expect(form.openRequestForm).toHaveBeenCalledTimes(1);
    const [prefill] = form.openRequestForm.mock.calls[0];
    expect(prefill.kind).toBe('machine_data');
    expect(prefill.facts.channel).toBe('SR01C:HCM2:SP');
    expect(prefill.facts.attempted_value).toBe(1.5);
    expect(prefill.subject_key).toBe('SR01C:HCM2:SP');
    expect(prefill.origin).toBe('limits');
    expect(prefill.title).toContain('SR01C:HCM2:SP');
  });

  test('a value outside the limits of a channel they hold offers a limit change', () => {
    const outside = {
      ...MACHINE_DATA_REQUEST,
      facts: { ...MACHINE_DATA_REQUEST.facts, violation_type: 'MAX_EXCEEDED' },
    };
    const line = /** @type {HTMLElement} */ (
      refusalLine(refused('w1', 'limits_violation', LIMITS, outside))
    );
    expect(line.querySelector('button')?.textContent).toBe(REQUEST_LIMIT_LABEL);
  });

  test('the prefill is a copy: editing it does not change what the next click sends', () => {
    const line = /** @type {HTMLElement} */ (
      refusalLine(refused('w1', 'limits_violation', LIMITS, MACHINE_DATA_REQUEST))
    );
    container.append(line);
    const button = /** @type {HTMLButtonElement} */ (offerIn(line));
    button.click();
    form.openRequestForm.mock.calls[0][0].facts.channel = 'changed';
    button.click();
    expect(form.openRequestForm.mock.calls[1][0].facts.channel).toBe('SR01C:HCM2:SP');
  });
});

describe('no offer', () => {
  test('a refusal whose request member is null offers nothing', () => {
    const line = /** @type {HTMLElement} */ (
      refusalLine(refused('w1', 'switch_off', 'Writes are off.', null))
    );
    expect(line.textContent).toBe('Writes are off.');
    expect(offerIn(line)).toBeNull();
  });

  test('a refusal with no request member, or a malformed one, offers nothing', () => {
    const bare = refusalLine({ is_error: true, refusal: { reason: 'switch_off', phrase: 'Off.' } });
    expect(offerIn(/** @type {HTMLElement} */ (bare))).toBeNull();
    const malformed = refusalLine(refused('w1', 'tier_never', TIER_NEVER, { facts: {} }));
    expect(offerIn(/** @type {HTMLElement} */ (malformed))).toBeNull();
  });

  test('no offer shows while Requests are unavailable, and it appears once they are', () => {
    boot.available = false;
    const r = createChatRenderer(container);
    r.handleEvent(write('w1'));
    r.handleEvent(refused('w1', 'tier_never', TIER_NEVER, ACCESS_REQUEST));

    const button = /** @type {HTMLButtonElement} */ (offerIn(container));
    expect(visible(button)).toBe(false);
    expect(phraseOf(/** @type {HTMLElement} */ (container.querySelector('.op-tool-refusal')))).toBe(
      TIER_NEVER
    );

    setAvailable(true);
    expect(visible(button)).toBe(true);

    setAvailable(false);
    expect(visible(button)).toBe(false);
  });

  test('a click while Requests are unavailable opens nothing', () => {
    const line = /** @type {HTMLElement} */ (
      refusalLine(refused('w1', 'tier_never', TIER_NEVER, ACCESS_REQUEST))
    );
    container.append(line);
    setAvailable(false);
    /** @type {HTMLButtonElement} */ (offerIn(line)).click();
    expect(form.openRequestForm).not.toHaveBeenCalled();
  });
});

describe('replay', () => {
  test('a replayed session offers the same request on its refused call', () => {
    const r = createChatRenderer(container);
    r.replay([
      { role: 'user', content: 'set the corrector' },
      {
        role: 'assistant',
        content: '',
        events: [
          write('w1'),
          {
            ...refused('w1', 'limits_violation', LIMITS, MACHINE_DATA_REQUEST),
            decision: 'denied',
          },
          { type: 'text', content: 'Refused.' },
          { type: 'result', ends_turn: true },
        ],
      },
    ]);

    const line = /** @type {HTMLElement} */ (container.querySelector('.op-tool-refusal'));
    expect(phraseOf(line)).toBe(LIMITS);
    const button = /** @type {HTMLButtonElement} */ (offerIn(container));
    expect(visible(button)).toBe(true);
    button.click();
    const [prefill] = form.openRequestForm.mock.calls[0];
    expect(prefill.kind).toBe('machine_data');
    expect(prefill.subject_key).toBe('SR01C:HCM2:SP');
  });

  test('a session replayed before availability is known shows the offer once it is', () => {
    boot.available = false;
    const r = createChatRenderer(container);
    r.replay([
      { role: 'user', content: 'write it' },
      {
        role: 'assistant',
        content: '',
        events: [
          write('w1'),
          refused('w1', 'tier_never', TIER_NEVER, ACCESS_REQUEST),
          { type: 'result', ends_turn: true },
        ],
      },
    ]);
    const button = /** @type {HTMLButtonElement} */ (offerIn(container));
    expect(visible(button)).toBe(false);
    setAvailable(true);
    expect(visible(button)).toBe(true);
  });
});
