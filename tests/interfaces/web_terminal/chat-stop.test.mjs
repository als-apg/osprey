// @ts-check
/**
 * Stopping the turn on screen (chat-stop.js):
 *   npx vitest run tests/interfaces/web_terminal/chat-stop.test.mjs
 *
 * Which turn a stop is sent for, what the operator reads when it fails, and
 * that no stop outlives the turn it was meant for. What the console shows
 * meanwhile, in the tab that sent the turn and in one that follows it, is in
 * chat.test.mjs.
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

/** The request to the server, answered by each test. */
const interrupt = vi.fn();
vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/chat-client.js', () => ({
  interrupt: (/** @type {any[]} */ ...args) => interrupt(...args),
}));

const JS = '../../../src/osprey/interfaces/web_terminal/static/js';
const { createTurnStop, STOP_DEADLINE_MS } = await import(`${JS}/chat-stop.js`);
const { STOP_OVERTAKEN_NOTICE, stopNotice } = await import(`${JS}/chat-notices.js`);

const NO_ANSWER = stopNotice(new Error('no answer'));
const REFUSED = Object.assign(new Error('HTTP 502: Bad Gateway'), {
  status: 502,
  slug: 'interrupt_failed',
});

beforeEach(() => {
  vi.useFakeTimers();
  interrupt.mockReset().mockResolvedValue({});
});
afterEach(() => vi.useRealTimers());

/** A request the test answers itself. */
function held() {
  /** @type {{ resolve: (value?: any) => void, reject: (err: unknown) => void }} */
  const answer = { resolve: () => {}, reject: () => {} };
  interrupt.mockReturnValueOnce(
    new Promise((resolve, reject) => Object.assign(answer, { resolve, reject }))
  );
  return answer;
}

/** A stop on session K1; *turn* is the turn on screen, none when left out. */
function mount(/** @type {number | undefined} */ turn = undefined) {
  const button = document.createElement('button');
  const withdraw = vi.fn();
  /** @type {string[]} */
  const notices = [];
  const stop = createTurnStop(button, {
    key: () => 'K1',
    withdraw,
    notify: (/** @type {string} */ message) => void notices.push(message),
  });
  if (turn !== undefined) stop.frame({ type: 'turn_start', seq: turn });
  return { stop, withdraw, notices, busy: () => button.getAttribute('aria-busy') === 'true' };
}

/** The turn each request so far named, in order. */
const turns = () => interrupt.mock.calls.map((call) => call[1].turn);
/** Whether the page dropped the nth request. @param {number} n */
const dropped = (n) => interrupt.mock.calls[n][1].signal.aborted;

const END = { type: 'result', ends_turn: true };

describe('the turn a stop names', () => {
  test('is the one whose start this tab saw, and its later frames do not change it', async () => {
    const { stop } = mount(7);
    stop.frame({ type: 'text', content: 'Reading.', seq: 8 });
    await stop.stop();

    expect(interrupt).toHaveBeenCalledWith(
      'K1',
      expect.objectContaining({ turn: 7, sendQueued: false })
    );
  });

  test("is the one the feed's snapshot says runs, not the snapshot's own number", async () => {
    const { stop } = mount();
    stop.frame({ type: 'hello', seq: 20, turn: 7, in_flight: true });
    await stop.stop();

    expect(turns()).toEqual([7]);
  });

  test('goes with a request to answer the queue next too', async () => {
    const { stop } = mount(7);
    expect(await stop.ask({ sendQueued: true })).toBe(true);

    expect(interrupt).toHaveBeenCalledWith(
      'K1',
      expect.objectContaining({ turn: 7, sendQueued: true })
    );
  });
});

describe('the answer', () => {
  test('a refusal is said once, and frees the button', async () => {
    interrupt.mockRejectedValue(REFUSED);
    const { stop, notices, busy } = mount(7);

    expect(await stop.stop()).toBe(false);
    expect(notices).toEqual([stopNotice(REFUSED)]);
    expect(busy()).toBe(false);
  });

  test('a refusal because another turn runs points at that turn', async () => {
    interrupt.mockRejectedValue(
      Object.assign(new Error('HTTP 409: Conflict'), { status: 409, slug: 'turn_ended' })
    );
    const { stop, notices } = mount(7);

    expect(await stop.stop()).toBe(false);
    expect(notices).toEqual([STOP_OVERTAKEN_NOTICE]);
  });

  test('one that comes after the deadline changes nothing that was said', async () => {
    const answer = held();
    const { stop, notices, busy } = mount(7);
    const asked = stop.stop();
    await vi.advanceTimersByTimeAsync(STOP_DEADLINE_MS - 1);
    expect(notices).toEqual([]);
    await vi.advanceTimersByTimeAsync(1);

    expect(await asked).toBe(false);
    answer.resolve({});
    await vi.runAllTimersAsync();
    expect(notices).toEqual([NO_ANSWER]);
    expect(busy()).toBe(false);
  });

  test('one that is in time leaves no deadline behind', async () => {
    const { stop, notices, busy } = mount(7);
    expect(await stop.stop()).toBe(true);
    await vi.advanceTimersByTimeAsync(2 * STOP_DEADLINE_MS);

    expect(notices).toEqual([]);
    // Taken is not ended: the stop is still asked until the turn's end arrives.
    expect(busy()).toBe(true);
    stop.frame(END);
    expect(busy()).toBe(false);
  });
});

test('a newer press takes over: the first is dropped, and only the second is answered for', async () => {
  const first = held();
  const second = held();
  const { stop, notices, busy } = mount(7);
  const asked = [stop.stop(), stop.stop()];
  expect([dropped(0), dropped(1)]).toEqual([true, false]);

  first.reject(new DOMException('aborted', 'AbortError'));
  expect(await asked[0]).toBe(false);
  expect(notices).toEqual([]);
  expect(busy()).toBe(true);

  second.reject(REFUSED);
  expect(await asked[1]).toBe(false);
  expect(notices).toEqual([stopNotice(REFUSED)]);
  expect(turns()).toEqual([7, 7]);
});

describe('the turn is over before the answer', () => {
  test.each([
    ['its last frame', END],
    ['a snapshot with nothing running', { type: 'hello', seq: 9, turn: 7, in_flight: false }],
  ])('%s drops the request, with nothing to say', async (_how, frame) => {
    const answer = held();
    const { stop, notices, busy } = mount(7);
    const asked = stop.stop();
    stop.frame(frame);
    expect(dropped(0)).toBe(true);
    expect(busy()).toBe(false);

    answer.reject(new DOMException('aborted', 'AbortError'));
    expect(await asked).toBe(false);
    expect(notices).toEqual([]);
  });

  test.each([
    ['the start of another turn', { type: 'turn_start', seq: 12 }],
    ['a snapshot of another turn', { type: 'hello', seq: 14, turn: 12, in_flight: true }],
  ])('%s, its own end unseen, drops the request and says so', async (_how, frame) => {
    held();
    const { stop, notices, busy } = mount(7);
    void stop.stop();
    stop.frame(frame);

    expect(dropped(0)).toBe(true);
    expect(busy()).toBe(false);
    expect(notices).toEqual([STOP_OVERTAKEN_NOTICE]);
    // Nothing is sent for the new turn until the operator presses again.
    expect(turns()).toEqual([7]);
    await stop.stop();
    expect(turns()).toEqual([7, 12]);
  });

  test('a snapshot of the same turn keeps the request', () => {
    held();
    const { stop, notices, busy } = mount(7);
    void stop.stop();
    stop.frame({ type: 'hello', seq: 9, turn: 7, in_flight: true });

    expect(dropped(0)).toBe(false);
    expect(busy()).toBe(true);
    expect(notices).toEqual([]);
  });
});

describe('a stop pressed before the turn has started', () => {
  test('withdraws the prompt once the server has answered', async () => {
    const answer = held();
    const { stop, withdraw, busy } = mount();
    const asked = stop.stop();
    expect(withdraw).not.toHaveBeenCalled();
    answer.resolve({});

    expect(await asked).toBe(true);
    expect(turns()).toEqual([null]);
    expect(withdraw).toHaveBeenCalledTimes(1);
    expect(busy()).toBe(false);
  });

  test('is asked again by number when the turn started meanwhile', async () => {
    const answer = held();
    const { stop, withdraw, notices } = mount();
    const asked = stop.stop();
    stop.frame({ type: 'turn_start', seq: 7 });
    expect(dropped(0)).toBe(false);
    answer.resolve({});

    expect(await asked).toBe(true);
    expect(turns()).toEqual([null, 7]);
    expect(withdraw).not.toHaveBeenCalled();
    expect(notices).toEqual([]);
  });

  test('keeps the prompt when it failed', async () => {
    interrupt.mockRejectedValue(REFUSED);
    const { stop, withdraw, notices } = mount();

    expect(await stop.stop()).toBe(false);
    expect(withdraw).not.toHaveBeenCalled();
    expect(notices).toEqual([stopNotice(REFUSED)]);
  });
});

test('a reset drops the request and forgets the turn', async () => {
  held();
  const { stop, withdraw, notices, busy } = mount(7);
  void stop.stop();
  stop.reset();
  expect(dropped(0)).toBe(true);
  expect(busy()).toBe(false);
  expect(notices).toEqual([]);

  // The next prompt's turn has not started: the stop names none, and withdraws it.
  await stop.stop();
  expect(turns()).toEqual([7, null]);
  expect(withdraw).toHaveBeenCalledTimes(1);
});

describe('a log drawn again', () => {
  test('says again what was said about the running turn', async () => {
    interrupt.mockRejectedValue(REFUSED);
    const { stop, notices } = mount(7);
    stop.redrawn();
    expect(notices).toEqual([]);
    await stop.stop();
    stop.redrawn();

    expect(notices).toEqual([stopNotice(REFUSED), stopNotice(REFUSED)]);
  });

  test.each([
    ['the turn ended', END],
    ['another turn runs', { type: 'turn_start', seq: 12 }],
  ])('says nothing once %s', async (_why, frame) => {
    interrupt.mockRejectedValue(REFUSED);
    const { stop, notices } = mount(7);
    await stop.stop();
    stop.frame(frame);
    stop.redrawn();

    expect(notices).toHaveLength(1);
  });
});
