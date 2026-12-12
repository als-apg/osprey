// @ts-check
/**
 * Unit tests for the settings page's proposed-changes client (settings-page/draft.js):
 *   npx vitest run tests/interfaces/web_terminal/settings-page/draft.test.mjs
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

/** @type {Array<{ url: string, onMessage: (data: any) => void, stopped: boolean }>} */
const streams = [];
vi.mock(
  '../../../../src/osprey/interfaces/web_terminal/static/js/api.js',
  async (importOriginal) => ({
    .../** @type {object} */ (await importOriginal()),
    createEventSource: (/** @type {string} */ url, /** @type {any} */ handlers) => {
      const stream = { url, onMessage: handlers.onMessage, stopped: false };
      streams.push(stream);
      return {
        stop: () => {
          stream.stopped = true;
        },
      };
    },
  })
);

import {
  NO_STAGING,
  draftLine,
  draftLines,
  ensureDraft,
  errorNote,
  isRefreshFrame,
  liveStaging,
  loadDraft,
  noTrayLine,
  offersControl,
  proposedNote,
  refusalNote,
  removeLine,
  resetDraft,
  selectControl,
  shownValue,
  stageError,
  stageLine,
  subscribeDraft,
  switchControl,
} from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/draft.js';

/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/draft.js').DraftLine} DraftLine */
/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/draft.js').ChangesOverview} ChangesOverview */
/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/draft.js').RowChange} RowChange */

/** @param {string} handle @param {any} value @param {string[]} [marks] @returns {DraftLine} */
function line(handle, value, marks = []) {
  return { id: handle, handle, old: null, new: value, marks, reason: '', drafted_by: 'person' };
}

/** @param {Partial<ChangesOverview>} [over] @returns {ChangesOverview} */
function changes(over = {}) {
  return {
    admin: false,
    can_stage: true,
    no_tray: null,
    copy: {
      tray: { proposed: 'proposed', add: 'Add to proposed changes' },
      marks: { loosens: 'LOOSENS', tightens: 'TIGHTENS', acts_outside: 'acts outside OSPREY' },
    },
    ...over,
  };
}

/** @param {Partial<RowChange>} [over] @returns {RowChange} */
function change(over = {}) {
  return {
    handle: 'code_review.enabled',
    type: 'bool',
    values: [],
    current: true,
    may_propose: true,
    ...over,
  };
}

/** @type {Array<{ url: string, init: RequestInit | undefined }>} */
let calls;
/** @type {(url: string, init: RequestInit | undefined) => { status: number, body: any }} */
let answer;

beforeEach(() => {
  calls = [];
  answer = () => ({ status: 200, body: { lines: [] } });
  vi.stubGlobal(
    'fetch',
    vi.fn(async (/** @type {string} */ url, /** @type {RequestInit | undefined} */ init) => {
      calls.push({ url, init });
      const { status, body } = answer(url, init);
      return {
        ok: status < 400,
        status,
        statusText: status < 400 ? 'OK' : 'Refused',
        json: async () => body,
      };
    })
  );
});

afterEach(() => {
  vi.unstubAllGlobals();
  resetDraft();
  streams.length = 0;
});

describe('the lines', () => {
  test('loadDraft reads the tray and keeps the lines by handle', async () => {
    answer = () => ({ status: 200, body: { lines: [line('a.b', 1), line('limits:X', null)] } });
    const read = await loadDraft();
    expect(read.map((l) => l.handle)).toEqual(['a.b', 'limits:X']);
    expect(calls[0].url).toMatch(/\/api\/settings-changes\/draft$/);
    expect(draftLine('limits:X')?.new).toBeNull();
    expect(draftLine('nope')).toBeNull();
  });

  test('ensureDraft reads once, then reuses the lines', async () => {
    await ensureDraft();
    await ensureDraft();
    expect(calls).toHaveLength(1);
  });

  test('stageLine posts handle, value and an empty reason, and keeps the served line', async () => {
    answer = () => ({
      status: 200,
      body: { line: line('approval.tools.x', 'skip', ['loosens']), removed: false },
    });
    const staged = await stageLine('approval.tools.x', 'skip');
    expect(calls[0].url).toMatch(/\/api\/settings-changes\/draft-line$/);
    expect(calls[0].init?.method).toBe('POST');
    expect(JSON.parse(String(calls[0].init?.body))).toEqual({
      handle: 'approval.tools.x',
      new: 'skip',
      reason: '',
    });
    expect(staged?.marks).toEqual(['loosens']);
    expect(draftLines()).toEqual([staged]);
  });

  test('a value back at its base: the server drops the line and so does the page', async () => {
    answer = () => ({ status: 200, body: { line: line('a.b', 2), removed: false } });
    await stageLine('a.b', 2);
    answer = () => ({ status: 200, body: { line: null, removed: true } });
    expect(await stageLine('a.b', 1)).toBeNull();
    expect(draftLine('a.b')).toBeNull();
  });

  test('a refusal is kept as the row error, thrown, and cleared by the next staging', async () => {
    const seen = vi.fn();
    subscribeDraft(seen);
    answer = () => ({ status: 400, body: { detail: 'That value is not one this setting takes.' } });
    await expect(stageLine('a.b', 9)).rejects.toThrow('That value is not one this setting takes.');
    expect(stageError('a.b')).toBe('Not added: That value is not one this setting takes.');
    expect(seen).toHaveBeenCalledTimes(2); // once staged at once, once put back
    answer = () => ({ status: 200, body: { line: line('a.b', 3), removed: false } });
    await stageLine('a.b', 3);
    expect(stageError('a.b')).toBeNull();
  });

  test('a staged value shows before the server answers, then the served line replaces it', async () => {
    /** @type {(value: { status: number, body: any }) => void} */
    let release = () => {};
    vi.stubGlobal(
      'fetch',
      vi.fn(
        () =>
          new Promise((resolve) => {
            release = ({ status, body }) =>
              resolve({ ok: status < 400, status, statusText: 'OK', json: async () => body });
          })
      )
    );
    const seen = vi.fn();
    subscribeDraft(seen);
    const pending = stageLine('code_review.enabled', false);
    expect(draftLine('code_review.enabled')?.new).toBe(false);
    expect(shownValue(liveStaging(changes()), change())).toBe(false);
    expect(seen).toHaveBeenCalledTimes(1);
    release({
      status: 200,
      body: { line: line('code_review.enabled', false, ['loosens']), removed: false },
    });
    expect((await pending)?.marks).toEqual(['loosens']);
    expect(draftLine('code_review.enabled')?.marks).toEqual(['loosens']);
  });

  test('a refused first staging leaves the row with no line', async () => {
    answer = () => ({ status: 400, body: { detail: 'No.' } });
    await expect(stageLine('a.b', 9)).rejects.toThrow('No.');
    expect(draftLine('a.b')).toBeNull();
    expect(draftLines()).toEqual([]);
  });

  test('a refused restaging puts the earlier line back as it was', async () => {
    const earlier = { ...line('a.b', 2, ['tightens']), old: 1 };
    answer = () => ({ status: 200, body: { line: earlier, removed: false } });
    await stageLine('a.b', 2);
    /** @type {any[]} */
    const shown = [];
    subscribeDraft(() => shown.push(draftLine('a.b')?.new ?? null));
    answer = () => ({ status: 400, body: { detail: 'No.' } });
    await expect(stageLine('a.b', 9)).rejects.toThrow('No.');
    expect(shown).toEqual([9, 2]);
    expect(draftLine('a.b')).toEqual(earlier);
  });

  test('a value back at the line base drops the line at once', async () => {
    answer = () => ({ status: 200, body: { line: { ...line('a.b', 2), old: 1 }, removed: false } });
    await stageLine('a.b', 2);
    /** @type {Array<DraftLine | null>} */
    const shown = [];
    subscribeDraft(() => shown.push(draftLine('a.b')));
    answer = () => ({ status: 200, body: { line: null, removed: true } });
    await stageLine('a.b', 1);
    expect(shown).toEqual([null, null]);
  });

  test('removeLine deletes by line id, URL-encoded, and drops it', async () => {
    answer = () => ({ status: 200, body: { lines: [line('limits:SR:MAG/1', 1)] } });
    await loadDraft();
    answer = () => ({ status: 200, body: { removed: true } });
    await removeLine('limits:SR:MAG/1');
    expect(calls[1].init?.method).toBe('DELETE');
    expect(calls[1].url).toMatch(/\/api\/settings-changes\/draft\/limits%3ASR%3AMAG%2F1$/);
    expect(draftLines()).toEqual([]);
  });
});

describe('subscribing', () => {
  test('one stream however many subscribers; the last stop closes it', () => {
    const stopA = subscribeDraft(() => {});
    const stopB = subscribeDraft(() => {});
    expect(streams).toHaveLength(1);
    expect(streams[0].url).toMatch(/^\/api\/files\/events\?client_id=/);
    stopA();
    expect(streams[0].stopped).toBe(false);
    stopB();
    expect(streams[0].stopped).toBe(true);
  });

  test('the refresh frame reads the lines again; other frames do not', async () => {
    const seen = vi.fn();
    subscribeDraft(seen);
    streams[0].onMessage({ type: 'safety_switches' });
    expect(calls).toHaveLength(0);
    answer = () => ({ status: 200, body: { lines: [line('a.b', 1)] } });
    streams[0].onMessage({ type: 'settings_changes' });
    await vi.waitFor(() => expect(seen).toHaveBeenCalled());
    expect(draftLine('a.b')?.new).toBe(1);
  });

  test('isRefreshFrame', () => {
    expect(isRefreshFrame({ type: 'settings_changes' })).toBe(true);
    expect(isRefreshFrame({ type: 'other' })).toBe(false);
    expect(isRefreshFrame(null)).toBe(false);
  });
});

describe('the shared control pieces', () => {
  test('a control only where the login can stage and may propose', () => {
    const staging = liveStaging(changes());
    expect(offersControl(staging, change())).toBe(true);
    expect(offersControl(staging, change({ may_propose: undefined }))).toBe(false);
    expect(offersControl(staging, null)).toBe(false);
    expect(offersControl(liveStaging(changes({ can_stage: false })), change())).toBe(false);
    expect(offersControl(NO_STAGING, change())).toBe(false);
  });

  test('a staged row shows the staged value; the note carries the served marks', async () => {
    answer = () => ({
      status: 200,
      body: { lines: [line('code_review.enabled', false, ['loosens'])] },
    });
    await loadDraft();
    const staging = liveStaging(changes());
    expect(shownValue(staging, change())).toBe(false);
    const note = /** @type {HTMLElement} */ (proposedNote(staging, change()));
    expect([...note.children].map((n) => n.textContent)).toEqual(['proposed', 'LOOSENS']);
    expect(proposedNote(staging, change({ handle: 'other' }))).toBeNull();
  });

  test('why a row has no control: the person-file reason before who can change it', () => {
    const staging = liveStaging(changes());
    const refused = change({
      may_propose: undefined,
      who_can_change: 'Only the admin can change this.',
    });
    expect(refusalNote(staging, refused)?.textContent).toBe('Only the admin can change this.');
    const noFile = { ...refused, person_file: false, person_file_reason: 'No file of its own.' };
    expect(refusalNote(staging, noFile)?.textContent).toBe('No file of its own.');
    expect(refusalNote(staging, change())).toBeNull();
    expect(refusalNote(liveStaging(changes({ can_stage: false })), refused)).toBeNull();
  });

  test('the no-tray line only when the login has no tray', () => {
    const noTray = 'Proposed changes are not available on this login.';
    expect(
      noTrayLine(liveStaging(changes({ can_stage: false, no_tray: noTray })))?.textContent
    ).toBe(noTray);
    expect(noTrayLine(liveStaging(changes()))).toBeNull();
    expect(noTrayLine(NO_STAGING)).toBeNull();
  });

  test('the error note shows the row error', async () => {
    answer = () => ({ status: 409, body: { detail: 'No tray.' } });
    await stageLine('a.b', 1).catch(() => {});
    expect(errorNote(liveStaging(changes()), change({ handle: 'a.b' }))?.textContent).toBe(
      'Not added: No tray.'
    );
  });

  test('the switch and the dropdown stage what is picked', () => {
    /** @type {Array<[string, any]>} */
    const staged = [];
    const staging = {
      ...NO_STAGING,
      changes: changes(),
      stage: (/** @type {string} */ h, /** @type {any} */ v) => void staged.push([h, v]),
    };
    const toggle = switchControl(staging, change(), 'Code review');
    const input = /** @type {HTMLInputElement} */ (toggle.querySelector('input'));
    expect(input.checked).toBe(true);
    input.checked = false;
    input.dispatchEvent(new Event('change'));
    const select = selectControl(
      staging,
      change({ handle: 'code_review.level', values: ['flag', 'block'], current: 'block' }),
      'When it objects',
      (v) => `word ${v}`
    );
    expect([...select.options].map((o) => o.textContent)).toEqual(['word flag', 'word block']);
    expect(select.value).toBe('block');
    select.value = 'flag';
    select.dispatchEvent(new Event('change'));
    expect(staged).toEqual([
      ['code_review.enabled', false],
      ['code_review.level', 'flag'],
    ]);
  });
});
