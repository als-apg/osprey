/**
 * Tests for how long the service keeps an unstarted draft (draft-keep.js)
 * and what the store does with it: the time left at several ages of a draft,
 * the warning in the last two minutes, the count that starts again with each
 * save the panel sees, the rule alone when the time cannot be known, and the
 * review of a draft that the service no longer keeps.
 */

import { describe, test, expect } from 'vitest';

import { storedConfig } from './_fixtures.mjs';
import {
  DRAFT_GONE,
  DRAFT_KEPT_MS,
  KEEP_RULE,
  keepNow,
} from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/draft-keep.js';
import {
  deriveScreen,
  initialState,
  reduce,
} from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/store.js';

const T0 = Date.parse('2026-12-01T10:00:00Z');
const MIN = 60_000;

/** A draft the service created at `T0`, as `GET jobs/{id}` sends it. */
const job = (over = {}) => ({
  job_id: 'j1',
  status: 'created',
  environment_name: 'injector',
  created_at: '2026-12-01T10:00:00.000000+00:00',
  ...over,
});

/**
 * The state after `events`, from the start.
 *
 * @param {import('../../../src/osprey/interfaces/optimizer_web/panels/optimizer/store.js').StoreEvent[]} events
 */
const replay = (events) => events.reduce(reduce, initialState());

/**
 * The state after the poll read the draft and its config at `T0`, then `more`.
 *
 * @param {any[]} [more]
 * @param {any} [read]  the job the poll read
 */
function held(more = [], read = job()) {
  return replay([
    { type: 'poll/job', job: read, at: T0 },
    { type: 'poll/config', jobId: 'j1', revision: 'rev-1', config: storedConfig(), at: T0 },
    ...more,
  ]);
}

/**
 * What the review says `ms` after `T0`.
 *
 * @param {any} state
 * @param {number} ms
 */
const at = (state, ms) => keepNow(state, T0 + ms);

describe('the time left', () => {
  test('is whole minutes, rounded down, then seconds in the last minute', () => {
    const state = held();
    const text = (/** @type {number} */ ms) => at(state, ms).text;
    expect(text(0)).toBe('This draft is kept for 10 more minutes.');
    expect(text(30_000)).toBe('This draft is kept for 9 more minutes.');
    expect(text(3 * MIN)).toBe('This draft is kept for 7 more minutes.');
    expect(text(8 * MIN)).toBe('This draft is kept for 2 more minutes.');
    expect(text(9 * MIN)).toBe('This draft is kept for 1 more minute.');
    expect(text(9 * MIN + 1000)).toBe('This draft is kept for 59 more seconds.');
    expect(text(10 * MIN - 1000)).toBe('This draft is kept for 1 more second.');
  });

  test('says when its words next change', () => {
    const state = held();
    // 6 min 30 s left: "6 more minutes" until 5 min 59 s are left.
    expect(at(state, 3.5 * MIN).next).toBe(31_000);
    // 30 s left: "30 more seconds" until 29 s are left.
    expect(at(state, 9.5 * MIN).next).toBe(1000);
  });

  test('is a warning under two minutes left', () => {
    const state = held();
    expect(at(state, 8 * MIN)).toMatchObject({ kind: 'left', warn: false });
    expect(at(state, 8 * MIN + 1000)).toMatchObject({ kind: 'left', warn: true });
    expect(at(state, 8 * MIN + 1000).text).toBe('This draft is kept for 1 more minute.');
    expect(at(state, 9.9 * MIN)).toMatchObject({ kind: 'left', warn: true });
  });

  test('is over when the time is over', () => {
    const state = held();
    expect(at(state, DRAFT_KEPT_MS + 250)).toMatchObject({
      kind: 'gone',
      text: DRAFT_GONE,
      warn: true,
      next: null,
    });
  });
});

describe('when the count starts', () => {
  test('a save the panel makes starts the count again', () => {
    const state = held([
      {
        type: 'setup/saved',
        note: { jobId: 'j1', tone: 'ok', text: 'Draft saved.', moved: [] },
        at: T0 + 7 * MIN,
      },
    ]);
    expect(at(state, 7 * MIN).text).toBe('This draft is kept for 10 more minutes.');
    expect(at(state, 12 * MIN)).toMatchObject({ kind: 'left', warn: false });
  });

  test('a new revision the poll reads starts the count at that read', () => {
    const state = held([
      { type: 'poll/job', job: job(), at: T0 + 4 * MIN },
      {
        type: 'poll/config',
        jobId: 'j1',
        revision: 'rev-2',
        config: storedConfig({ n_iterations: 9 }),
        at: T0 + 4 * MIN,
      },
    ]);
    expect(at(state, 4 * MIN).text).toBe('This draft is kept for 10 more minutes.');
  });

  test('a read of the same revision, or a first read of a draft, is not a save', () => {
    const same = held([
      { type: 'poll/config', jobId: 'j1', revision: 'rev-1', config: storedConfig(), at: T0 + MIN },
    ]);
    expect(at(same, MIN).text).toBe('This draft is kept for 9 more minutes.');
    // The panel opened four minutes after the draft was made.
    const late = replay([
      { type: 'poll/job', job: job(), at: T0 + 4 * MIN },
      {
        type: 'poll/config',
        jobId: 'j1',
        revision: 'rev-1',
        config: storedConfig(),
        at: T0 + 4 * MIN,
      },
    ]);
    expect(at(late, 4 * MIN).text).toBe('This draft is kept for 6 more minutes.');
  });
});

describe('when the time cannot be known', () => {
  test('a draft with no creation time states the rule', () => {
    for (const created_at of [undefined, null, '', 'not a time']) {
      const state = held([], job({ created_at }));
      expect(at(state, 0)).toMatchObject({
        kind: 'rule',
        text: KEEP_RULE,
        warn: false,
        next: null,
      });
    }
    expect(KEEP_RULE).toBe('An unstarted draft is kept for 10 minutes after its last save.');
  });

  test('a read of the draft well after the count ended states the rule', () => {
    // Saved again before the panel opened: the count from its creation ends early.
    const soon = held([{ type: 'poll/job', job: job(), at: T0 + DRAFT_KEPT_MS + 4000 }]);
    expect(at(soon, DRAFT_KEPT_MS + 4000).kind).toBe('gone');
    const late = held([{ type: 'poll/job', job: job(), at: T0 + DRAFT_KEPT_MS + 6000 }]);
    expect(at(late, DRAFT_KEPT_MS + 6000)).toMatchObject({ kind: 'rule', text: KEEP_RULE });
  });
});

describe('a draft the service no longer keeps', () => {
  /** The poll found no current job where the draft was. */
  const lapsed = (more = /** @type {any[]} */ ([])) =>
    held([{ type: 'poll/job', job: null, at: T0 + MIN }, ...more]);

  test('stays on its review, with Start held and its values kept', () => {
    const state = lapsed();
    expect(state.job).toBeNull();
    const screen = deriveScreen(state);
    expect(screen.id).toBe('review');
    expect(screen.gate).toEqual({ enabled: false, reason: DRAFT_GONE, warnings: [] });
    expect(screen.config).toEqual(storedConfig());
    expect(screen.job?.job_id).toBe('j1');
    expect(screen.subject).toEqual({ environment: 'injector', target: 'va' });
    expect(at(state, MIN)).toMatchObject({ kind: 'gone', text: DRAFT_GONE });
    // The next reads find no current job either.
    expect(deriveScreen(reduce(state, { type: 'poll/job', job: null, at: T0 + 2 * MIN })).id).toBe(
      'review'
    );
  });

  test('leaves the screen when a new draft comes or a set-up opens', () => {
    const next = lapsed([{ type: 'poll/job', job: job({ job_id: 'j2' }), at: T0 + 2 * MIN }]);
    expect(next.draftKeep.gone).toBeNull();
    const setUp = lapsed([
      { type: 'setup/open', jobId: null, environment: 'injector', target: 'va', id: 1 },
      { type: 'setup/close' },
    ]);
    expect(deriveScreen(setUp).id).toBe('empty');
  });

  test('is not noted while a set-up is open, nor for a job that was not a draft', () => {
    const setUp = held([
      { type: 'setup/open', jobId: null, environment: 'injector', target: 'va', id: 1 },
      { type: 'poll/job', job: null, at: T0 + MIN },
      { type: 'setup/close' },
    ]);
    expect(deriveScreen(setUp).id).toBe('empty');
    const ended = replay([
      { type: 'poll/job', job: job({ status: 'completed' }), at: T0 },
      { type: 'poll/job', job: null, at: T0 + MIN },
    ]);
    expect(deriveScreen(ended).id).toBe('empty');
  });
});
