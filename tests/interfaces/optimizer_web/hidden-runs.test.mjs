/**
 * Tests for the list of stored runs removed from the history, as the store
 * holds it (hidden-runs.js): a read, a change and its answer, the stale read
 * that must not undo a change, Show, and the note of a failed action.
 */

import { describe, test, expect } from 'vitest';

import { hiddenIds } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/hidden-runs.js';
import {
  initialState,
  reduce,
} from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/store.js';

/** @typedef {import('../../../src/osprey/interfaces/optimizer_web/panels/optimizer/store.js').StoreEvent} StoreEvent */

/** @param {StoreEvent[]} events */
const run = (events) => events.reduce(reduce, initialState());

describe('the list of removed runs in the store', () => {
  test('starts empty, not shown, with nothing under way', () => {
    expect(initialState().hidden).toEqual({
      ids: [],
      show: false,
      pending: false,
      note: null,
      version: 0,
    });
  });

  test('a read gives the list; the same list read again changes nothing', () => {
    const state = run([{ type: 'hidden/read', ids: ['env/a'], version: 0 }]);
    expect(state.hidden.ids).toEqual(['env/a']);
    expect(reduce(state, { type: 'hidden/read', ids: ['env/a'], version: 0 })).toBe(state);
  });

  test('the answer to a change is the list after it; a read sent before it is dropped', () => {
    const state = run([
      { type: 'hidden/read', ids: ['env/a'], version: 0 },
      { type: 'hidden/sent' },
      // A read that answers while the change is under way says less than the change.
      { type: 'hidden/read', ids: [], version: 0 },
      { type: 'hidden/answered', ids: ['env/a', 'env/b'], error: null },
      // A read sent before the change answered.
      { type: 'hidden/read', ids: ['env/a'], version: 0 },
    ]);
    expect(state.hidden).toMatchObject({ ids: ['env/a', 'env/b'], pending: false, version: 1 });
    const later = reduce(state, { type: 'hidden/read', ids: ['env/c'], version: 1 });
    expect(later.hidden.ids).toEqual(['env/c']);
  });

  test('a refused change keeps the list and holds the reason; the next change takes it away', () => {
    const state = run([
      { type: 'hidden/read', ids: ['env/a'], version: 0 },
      { type: 'hidden/sent' },
      { type: 'hidden/answered', ids: null, error: 'Not removed from the history: no directory' },
    ]);
    expect(state.hidden).toMatchObject({
      ids: ['env/a'],
      pending: false,
      version: 0,
      note: 'Not removed from the history: no directory',
    });
    expect(reduce(state, { type: 'hidden/sent' }).hidden.note).toBeNull();
    expect(reduce(state, { type: 'hidden/note', text: null }).hidden.note).toBeNull();
  });

  test('Show lists the removed runs again; a list left empty turns it off', () => {
    const shown = run([
      { type: 'hidden/read', ids: ['env/a'], version: 0 },
      { type: 'hidden/show', show: true },
    ]);
    expect(shown.hidden.show).toBe(true);
    const emptied = [
      /** @type {StoreEvent} */ ({ type: 'hidden/sent' }),
      /** @type {StoreEvent} */ ({ type: 'hidden/answered', ids: [], error: null }),
    ].reduce(reduce, shown);
    expect(emptied.hidden).toMatchObject({ ids: [], show: false });
    const read = reduce(shown, { type: 'hidden/read', ids: [], version: 0 });
    expect(read.hidden).toMatchObject({ ids: [], show: false });
  });

  test.each([
    [{ hidden: ['env/a', 'env/b'] }, ['env/a', 'env/b']],
    [{ hidden: [] }, []],
    [{ hidden: 'env/a' }, null],
    [{ hidden: ['env/a', 3] }, null],
    [{}, null],
    [null, null],
  ])('hiddenIds(%j)', (data, expected) => {
    expect(hiddenIds(data)).toEqual(expected);
  });
});
