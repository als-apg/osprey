// @ts-check
/**
 * Unit tests for bounded-read.js, the timing rule of a read that repeats: one
 * at a time, each with a deadline, and a deadline is a failure the caller hears
 * about.
 *
 *   npx vitest run tests/interfaces/design_system/bounded-read.test.mjs
 */

import { test, expect, beforeEach, afterEach, vi } from 'vitest';

import { READ_DEADLINE_MS, createBoundedRead } from '/design-system/js/bounded-read.js';

/** The reads started, oldest first, each open until the test settles it. */
/** @type {{signal: AbortSignal, answer: (value: any) => void, fail: (err: Error) => void}[]} */
let started;
/** @type {string[]} */
let heard;
/** @type {ReturnType<typeof createBoundedRead>} */
let reads;

/** Let the promise chain of a settled read run. */
const settle = () => vi.advanceTimersByTimeAsync(0);

beforeEach(() => {
  vi.useFakeTimers();
  started = [];
  heard = [];
  reads = createBoundedRead({
    // As fetch does: an aborted request rejects.
    read: (signal) =>
      new Promise((resolve, reject) => {
        started.push({ signal, answer: resolve, fail: reject });
        signal.addEventListener('abort', () => reject(new DOMException('gone', 'AbortError')));
      }),
    onAnswer: (value) => heard.push(`answer ${value}`),
    onFailure: (err) => heard.push(err instanceof Error ? err.message : String(err)),
  });
});

afterEach(() => {
  reads.cancel();
  vi.useRealTimers();
});

test('a tick starts a read, and none while one is out', async () => {
  reads.tick();
  reads.tick();
  expect(started).toHaveLength(1);
  expect(started[0].signal.aborted).toBe(false);

  started[0].answer(1);
  await settle();
  expect(heard).toEqual(['answer 1']);
  reads.tick();
  expect(started).toHaveLength(2);
});

test('hints during a read cause one read after it, however many there were', async () => {
  reads.hint();
  reads.hint();
  reads.hint();
  expect(started).toHaveLength(1);

  started[0].answer(1);
  await settle();
  expect(started).toHaveLength(2);
  started[1].answer(2);
  await settle();
  expect(heard).toEqual(['answer 1', 'answer 2']);
  expect(started).toHaveLength(2);
});

test('a read asked for now aborts the one that is out, which is heard no more', async () => {
  reads.tick();
  reads.hint();
  const asked = reads.now();
  expect(started[0].signal.aborted).toBe(true);
  expect(started).toHaveLength(2);

  started[1].answer('new');
  await asked;
  await settle();
  expect(heard).toEqual(['answer new']);
  // It is newer than the hint, so it is the read the hint asked for.
  expect(started).toHaveLength(2);
});

test('a read with no answer ends at the deadline, aborted and heard as a failure', async () => {
  reads.tick();
  await vi.advanceTimersByTimeAsync(READ_DEADLINE_MS - 1);
  expect(heard).toEqual([]);

  await vi.advanceTimersByTimeAsync(1);
  expect(heard).toEqual([`no answer within ${READ_DEADLINE_MS / 1000} s`]);
  expect(started[0].signal.aborted).toBe(true);

  reads.tick();
  expect(started).toHaveLength(2);
});

test('a read that fails is heard, and the hint it met is still read', async () => {
  reads.tick();
  reads.hint();
  started[0].fail(new Error('down'));
  await settle();
  expect(heard).toEqual(['down']);
  expect(started).toHaveLength(2);
});

test('cancel ends the read in silence', async () => {
  reads.tick();
  reads.hint();
  reads.cancel();
  await vi.advanceTimersByTimeAsync(READ_DEADLINE_MS * 2);
  expect(started).toHaveLength(1);
  expect(started[0].signal.aborted).toBe(true);
  expect(heard).toEqual([]);
});
