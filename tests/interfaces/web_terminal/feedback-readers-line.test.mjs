/**
 * The Feedback form says who reads a submission, and points to the Problem
 * request a send filed.
 *
 * - When the Requests availability read (`requestsAvailable()` in
 *   requests-boot.js) says yes, a send is a Problem request that receivers
 *   read, so the form carries one readers line. Otherwise the form is as it
 *   was: no line.
 * - `sendFeedback` surfaces the server's `request_id` as `requestId` and
 *   announces it through `onRequestFiled`; the open dialog then shows a
 *   pointer that opens the Requests dialog on that request.
 *
 * requests-boot.js and palette.js are mocked: the availability, its change
 * subscription and `openRequests` are the whole contract the form uses.
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

const requests = vi.hoisted(() => ({
  available: false,
  /** @type {Set<(state: any) => void>} */
  listeners: new Set(),
  /** @type {any[]} */
  opened: [],
}));

vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/requests-boot.js', () => ({
  requestsAvailable: () => requests.available,
  onRequestsChange: (/** @type {(state: any) => void} */ listener) => {
    requests.listeners.add(listener);
    return () => requests.listeners.delete(listener);
  },
  openRequests: (options = {}) => {
    requests.opened.push(options);
    return { api: { isOpen: () => true } };
  },
}));

vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/palette.js', () => ({
  isOpen: () => false,
}));

const { FeedbackModal, READERS_LINE, REQUEST_POINTER_TEXT, REQUEST_POINTER_ACTION } =
  await import('../../../src/osprey/interfaces/web_terminal/static/js/feedback-modal.js');
const { sendFeedback, onRequestFiled } =
  await import('../../../src/osprey/interfaces/web_terminal/static/js/feedback-client.js');

/** @param {boolean} available */
function setAvailable(available) {
  requests.available = available;
  for (const listener of [...requests.listeners]) {
    listener({ available, count: 0, newest: null });
  }
}

/** @param {unknown} data */
function jsonResponse(data) {
  return { ok: true, status: 200, text: async () => JSON.stringify(data) };
}

/**
 * A Local form.
 *
 * @returns {import('../../../src/osprey/interfaces/web_terminal/static/js/feedback-client.js').FeedbackForm}
 */
function localForm() {
  return {
    text: 'the orbit plot froze',
    channel: 'local',
    tracker: null,
    metadataOn: true,
    contextOn: false,
    sessionId: null,
  };
}

/** @param {unknown} data */
function depsAnswering(data) {
  return { fetch: vi.fn(async () => jsonResponse(data)) };
}

function readersLine() {
  return document.querySelector('.feedback-readers');
}

function pointer() {
  return document.querySelector('.feedback-request-pointer');
}

/** @type {InstanceType<typeof FeedbackModal>|null} */
let modal = null;

beforeEach(() => {
  requests.available = false;
  requests.listeners.clear();
  requests.opened = [];
});

afterEach(() => {
  if (modal) modal.close();
  modal = null;
  document.body.replaceChildren();
});

describe('readers line', () => {
  test('the line names who reads the text and the attached session context', () => {
    expect(READERS_LINE).toMatch(/people who run this deployment/);
    expect(READERS_LINE).toMatch(/session context/);
  });

  test('shown when Requests are available', () => {
    requests.available = true;
    modal = new FeedbackModal();
    modal.open();
    const line = readersLine();
    expect(line).not.toBeNull();
    expect(line?.textContent).toBe(READERS_LINE);
    expect(line?.hasAttribute('hidden')).toBe(false);
  });

  test('absent when Requests are not available: the form keeps its text', () => {
    modal = new FeedbackModal();
    modal.open();
    const line = readersLine();
    expect(line === null || line.hasAttribute('hidden')).toBe(true);
    expect(document.body.textContent).not.toContain(READERS_LINE);
  });

  test('follows an availability change while the dialog is open', () => {
    modal = new FeedbackModal();
    modal.open();
    expect(document.body.textContent).not.toContain(READERS_LINE);
    setAvailable(true);
    expect(readersLine()?.textContent).toBe(READERS_LINE);
    expect(readersLine()?.hasAttribute('hidden')).toBe(false);
    setAvailable(false);
    expect(document.body.textContent).not.toContain(READERS_LINE);
  });

  test('a closed dialog stops listening', () => {
    modal = new FeedbackModal();
    modal.open();
    expect(requests.listeners.size).toBe(1);
    modal.close();
    expect(requests.listeners.size).toBe(0);
  });
});

describe('sendFeedback reports the filed Problem request', () => {
  test('requestId carries the server request_id', async () => {
    const result = await sendFeedback(
      localForm(),
      depsAnswering({ id: 'fb-1', payload: 'x', context_status: null, request_id: 'rq-9' })
    );
    expect(result.requestId).toBe('rq-9');
  });

  test('requestId is null when the send filed no request', async () => {
    const result = await sendFeedback(
      localForm(),
      depsAnswering({ id: 'fb-1', payload: 'x', context_status: null, request_id: null })
    );
    expect(result.requestId).toBeNull();
    expect(result.request).toBeNull();
  });

  test('request carries the filed request as the server read it back', async () => {
    const filed = { id: 'rq-9', kind: 'problem', state: 'waiting' };
    const result = await sendFeedback(
      localForm(),
      depsAnswering({ id: 'fb-1', payload: 'x', request_id: 'rq-9', request: filed })
    );
    expect(result.request).toEqual(filed);
  });

  test('onRequestFiled hears a filing, and only a filing', async () => {
    const heard = vi.fn();
    const stop = onRequestFiled(heard);
    await sendFeedback(localForm(), depsAnswering({ id: 'fb-1', request_id: null }));
    expect(heard).not.toHaveBeenCalled();
    await sendFeedback(localForm(), depsAnswering({ id: 'fb-2', request_id: 'rq-2' }));
    expect(heard).toHaveBeenCalledWith('rq-2');
    stop();
    await sendFeedback(localForm(), depsAnswering({ id: 'fb-3', request_id: 'rq-3' }));
    expect(heard).toHaveBeenCalledTimes(1);
  });

  test('an outbound send reports the filed request too', async () => {
    const heard = vi.fn();
    const stop = onRequestFiled(heard);
    const result = await sendFeedback(
      {
        ...localForm(),
        channel: 'github',
        tracker: { kind: 'github', target: 'o/r' },
      },
      { ...depsAnswering({ id: 'fb-4', request_id: 'rq-4' }), windowOpen: vi.fn() }
    );
    stop();
    expect(result.requestId).toBe('rq-4');
    expect(heard).toHaveBeenCalledWith('rq-4');
  });
});

describe('pointer to the Problem request after sending', () => {
  /**
   * A modal whose Send hands the form to the real transport, as feedback-boot
   * does.
   *
   * @param {unknown} data - the send endpoint's answer
   * @returns {Promise<void>} settles when the send has
   */
  function sendThrough(data) {
    /** @type {Promise<unknown>} */
    let pending = Promise.resolve();
    modal = new FeedbackModal({
      onSubmit: (state) => {
        pending = sendFeedback(state, depsAnswering(data));
      },
    });
    modal.open();
    /** @type {HTMLButtonElement|null} */
    const send = document.querySelector('.feedback-send');
    send?.click();
    return pending.then(() => undefined);
  }

  test('a send that filed a request shows the pointer, which opens Requests on it', async () => {
    requests.available = true;
    await sendThrough({ id: 'fb-1', request_id: 'rq-7' });
    const line = pointer();
    expect(line).not.toBeNull();
    expect(line?.textContent).toContain(REQUEST_POINTER_TEXT);
    /** @type {HTMLButtonElement|null|undefined} */
    const open = line?.querySelector('button');
    expect(open?.textContent).toBe(REQUEST_POINTER_ACTION);
    open?.click();
    expect(requests.opened).toEqual([expect.objectContaining({ select: 'rq-7' })]);
    // The feedback dialog makes way for the Requests dialog.
    expect(modal?.isOpen()).toBe(false);
  });

  test('a send that filed none shows no pointer', async () => {
    await sendThrough({ id: 'fb-1', request_id: null });
    expect(pointer()).toBeNull();
  });

  test('the next action clears the previous pointer', async () => {
    requests.available = true;
    await sendThrough({ id: 'fb-1', request_id: 'rq-7' });
    expect(pointer()).not.toBeNull();
    /** @type {HTMLButtonElement|null} */
    const send = document.querySelector('.feedback-send');
    send?.click();
    expect(pointer()).toBeNull();
  });

  test('a filing announced after the dialog closed draws nothing', async () => {
    let release = () => {};
    const gate = new Promise((resolve) => {
      release = () => resolve(jsonResponse({ id: 'fb-1', request_id: 'rq-8' }));
    });
    /** @type {Promise<unknown>} */
    let pending = Promise.resolve();
    modal = new FeedbackModal({
      onSubmit: (state) => {
        pending = sendFeedback(state, { fetch: vi.fn(() => gate) });
      },
    });
    modal.open();
    /** @type {HTMLButtonElement|null} */
    const send = document.querySelector('.feedback-send');
    send?.click();
    modal.close();
    release();
    await pending;
    expect(pointer()).toBeNull();
  });
});
