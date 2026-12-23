// @ts-check
/**
 * Unit tests for the `rebuilt` mark's guard against a late listing
 * (session-rebuilt.js):
 *   npx vitest run tests/interfaces/web_terminal/session-rebuilt.test.mjs
 *
 * A `session_rebuilt` frame is noted at a clock tick; a listing knows the tick
 * it was read at. A frame newer than a listing is applied again over that
 * listing's rows, and a frame the listing already knew is forgotten.
 *
 * Module isolation: the noted frames are module-private, so each test gets a
 * fresh module instance via vi.resetModules() + dynamic import.
 */

import { beforeEach, describe, expect, test, vi } from 'vitest';

/** @type {typeof import('../../../src/osprey/interfaces/web_terminal/static/js/session-rebuilt.js')} */
let guard;

const T1 = 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa';
const T2 = 'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb';

/** @param {boolean} [first] @param {boolean} [second] */
const listing = (first = true, second = true) => [
  { transcript_id: T1, rebuilt: first },
  { transcript_id: T2, rebuilt: second },
];

beforeEach(async () => {
  vi.resetModules();
  guard = await import('../../../src/osprey/interfaces/web_terminal/static/js/session-rebuilt.js');
});

describe('a session_rebuilt frame', () => {
  test('takes the mark off every held row of that session, and says whether one carried it', () => {
    const rows = [...listing(), { transcript_id: T1, rebuilt: true }];
    expect(guard.toldRebuilt(rows, T1, 1)).toBe(true);
    expect(rows.map((r) => r.rebuilt)).toEqual([false, true, false]);
    expect(guard.toldRebuilt(rows, T1, 2)).toBe(false);
  });

  test('for a session no row holds changes nothing', () => {
    const rows = listing(true, false);
    expect(guard.toldRebuilt(rows, 'cccccccc-cccc-4ccc-8ccc-cccccccccccc', 1)).toBe(false);
    expect(rows.map((r) => r.rebuilt)).toEqual([true, false]);
  });
});

describe('a listing', () => {
  test('read before the frame has the frame applied again over its rows', () => {
    guard.toldRebuilt(listing(), T1, 3);
    const late = listing();
    guard.keepToldRebuilt(late, 2);
    expect(late.map((r) => r.rebuilt)).toEqual([false, true]);
  });

  test('read before a frame for a session not yet held still loses that mark', () => {
    guard.toldRebuilt([], T2, 3);
    const late = listing();
    guard.keepToldRebuilt(late, 2);
    expect(late.map((r) => r.rebuilt)).toEqual([true, false]);
  });

  test('read at or after the frame is the server answer, and the frame is forgotten', () => {
    guard.toldRebuilt(listing(), T1, 3);
    const fresh = listing();
    guard.keepToldRebuilt(fresh, 3);
    expect(fresh.map((r) => r.rebuilt)).toEqual([true, true]);
    // Forgotten: even a listing stamped earlier is no longer touched.
    const other = listing();
    guard.keepToldRebuilt(other, 0);
    expect(other.map((r) => r.rebuilt)).toEqual([true, true]);
  });

  test('two late listings in a row both keep the frame', () => {
    guard.toldRebuilt(listing(), T1, 5);
    for (const asOf of [3, 4]) {
      const late = listing();
      guard.keepToldRebuilt(late, asOf);
      expect(late[0].rebuilt).toBe(false);
    }
  });
});
