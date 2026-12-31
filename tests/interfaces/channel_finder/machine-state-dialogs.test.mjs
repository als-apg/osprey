// @ts-check
/**
 * The actions of the Machine state view (machine-state-dialogs.js): the menus
 * of a side and of a saved state, and the dialogs that save, mark and delete.
 *   npx vitest run tests/interfaces/channel_finder/machine-state-dialogs.test.mjs
 */

import { afterEach, beforeEach, describe, expect, test, vi } from 'vitest';

import { clearToasts } from '../../../src/osprey/interfaces/design_system/static/js/toast.js';
import {
  closeDialogs,
  openSaveDialog,
  openSideMenu,
  openStateMenu,
} from '../../../src/osprey/interfaces/channel_finder/static/js/machine-state-dialogs.js';
import { THEN, status, summary } from './machine-state-answers.mjs';

const BAD = '"><img src=x>';
const GOOD = summary('s1', { name: 'Good beam', reference: true });

/** @type {{ route: string, body: any }[]} */
let sent = [];
/** The answer to each route. @type {Record<string, any>} */
let answers = {};
/** @type {HTMLButtonElement} */
let anchor;
const done = vi.fn();
const opener = () => anchor;

beforeEach(() => {
  sent = [];
  answers = { states: summary('s9', { name: 'New' }), reference: null, delete: null };
  done.mockClear();
  document.documentElement.dataset.facilityTimezone = 'America/Los_Angeles';
  window.history.replaceState(null, '', '/u/a/panel/channel-finder/?embedded=true');
  anchor = document.createElement('button');
  document.body.replaceChildren(anchor);
  vi.stubGlobal(
    'fetch',
    vi.fn(async (/** @type {string} */ url, /** @type {RequestInit} */ opts) => {
      const route = new URL(url, 'http://host').pathname.split('/api/')[1];
      sent.push({ route, body: JSON.parse(String(opts.body)) });
      const answer = await answers[route];
      return answer instanceof Response ? answer : Response.json(answer);
    })
  );
});

afterEach(() => {
  closeDialogs();
  clearToasts();
  vi.unstubAllGlobals();
  delete document.documentElement.dataset.facilityTimezone;
  window.history.replaceState(null, '', '/');
});

/** @param {number} code @param {string} detail */
const refusal = (code, detail) => Response.json({ detail }, { status: code });

/** @param {string} selector @returns {any} */
const $ = (selector) => document.querySelector(selector);
const alert = () => $('dialog [role="alert"]:not([hidden])')?.textContent.trim();
const toast = () => $('.osprey-toast')?.textContent;
const confirm = () => $('dialog button[type="submit"]');
const cancel = () => $('dialog [data-dialog-cancel]');
/** @param {Element|null} el */
const text = (el) => el?.textContent?.replace(/\s+/g, ' ').trim();

/** An answer that waits for its release. */
function held() {
  /** @type {(value: any) => void} */
  let release = () => {};
  const answer = new Promise((resolve) => {
    release = resolve;
  });
  return { answer, release };
}

describe('saving', () => {
  /** @param {Partial<Parameters<typeof openSaveDialog>[0]>} [over] */
  const open = (over = {}) =>
    openSaveDialog({ count: 1640, moments: [], reference: GOOD, opener, done, ...over });

  test('sends the name and the comment, says so and gives the focus back', async () => {
    open();
    expect($('dialog').open).toBe(true);
    expect($('dialog').getAttribute('aria-labelledby')).toBe($('dialog h2').id);
    expect($('dialog').textContent).toContain('Reads the 1,640 channels of the list now');
    expect($('dialog').textContent).toContain('Nothing is written to the machine.');
    expect($('[name="at"]')).toBeNull();
    expect(document.activeElement).toBe($('[name="name"]'));
    $('[name="name"]').value = 'New';
    $('[name="comment"]').value = 'Why';
    confirm().click();
    await vi.waitFor(() => expect($('dialog')).toBeNull());
    expect(sent).toEqual([{ route: 'states', body: { name: 'New', comment: 'Why' } }]);
    expect(toast()).toBe('“New” is saved.');
    expect(done).toHaveBeenCalledTimes(1);
    expect(document.activeElement).toBe(anchor);
  });

  test('says how many channels gave no value', async () => {
    answers.states = summary('s9', { name: 'New', missing_count: 1200 });
    open();
    $('[name="name"]').value = 'New';
    confirm().click();
    await vi.waitFor(() => expect(toast()).toBe('“New” is saved. 1,200 channels gave no value.'));
    clearToasts();
    answers.states = summary('s9', { name: 'New', missing_count: 1 });
    open();
    $('[name="name"]').value = 'New';
    confirm().click();
    await vi.waitFor(() => expect(toast()).toBe('“New” is saved. 1 channel gave no value.'));
  });

  test('offers the past moment that is shown, and starts at now', async () => {
    open({ moments: [THEN] });
    const [now, past] = document.querySelectorAll('[name="at"]');
    expect(/** @type {HTMLInputElement} */ (now).checked).toBe(true);
    expect(text(past.closest('label'))).toMatch(/2026.*from the archiver$/);
    /** @type {HTMLInputElement} */ (past).checked = true;
    $('[name="name"]').value = 'Then';
    confirm().click();
    await vi.waitFor(() =>
      expect(sent).toEqual([{ route: 'states', body: { name: 'Then', comment: '', at: THEN } }])
    );
  });

  test('marks the saved state as the reference when asked to', async () => {
    open();
    expect(text($('[name="reference"]').closest('label'))).toBe(
      'Make this the reference “Good beam” is the reference now.'
    );
    $('[name="name"]').value = 'New';
    $('[name="reference"]').checked = true;
    confirm().click();
    await vi.waitFor(() => expect($('dialog')).toBeNull());
    expect(sent[1]).toEqual({ route: 'reference', body: { id: 's9' } });
    expect(done).toHaveBeenCalledTimes(1);
  });

  test('a refusal shows in the dialog, which stays with what was typed', async () => {
    const said = "A saved state is already named 'New'";
    answers.states = refusal(409, said);
    open();
    expect(alert()).toBeUndefined();
    $('[name="name"]').value = 'New';
    confirm().click();
    await vi.waitFor(() => expect(alert()).toBe(said));
    expect($('[name="name"]').value).toBe('New');
    // The answer can be lost after the save was stored: the list is read again.
    expect(done).toHaveBeenCalledTimes(1);
    answers.states = summary('s9', { name: 'Newer' });
    $('[name="name"]').value = 'Newer';
    confirm().click();
    expect(alert()).toBeUndefined();
    await vi.waitFor(() => expect($('dialog')).toBeNull());
  });

  test('a refused mark says that the state is saved and does not save again', async () => {
    answers.reference = new Response('Not allowed here.', { status: 403 });
    open();
    $('[name="name"]').value = 'New';
    $('[name="reference"]').checked = true;
    confirm().click();
    await vi.waitFor(() =>
      expect(alert()).toBe('“New” is saved. It is not marked as the reference: Not allowed here.')
    );
    expect(confirm()).toBeNull();
    expect($('[name="name"]').closest('fieldset').disabled).toBe(true);
    expect(text(cancel())).toBe('Close');
    expect(document.activeElement).toBe(cancel());
    cancel().click();
    expect($('dialog')).toBeNull();
    expect(sent).toHaveLength(2);
  });

  test('is sent once however often it is pressed', async () => {
    const { answer, release } = held();
    answers.states = answer;
    open();
    $('[name="name"]').value = 'New';
    confirm().click();
    confirm().click();
    expect(text(confirm())).toBe('Saving…');
    expect(confirm().getAttribute('aria-disabled')).toBe('true');
    release(summary('s9', { name: 'New' }));
    await vi.waitFor(() => expect($('dialog')).toBeNull());
    expect(sent).toHaveLength(1);
  });

  test('left before the answer, still says how it ended', async () => {
    const { answer, release } = held();
    answers.states = answer;
    open();
    $('[name="name"]').value = 'New';
    confirm().click();
    cancel().click();
    expect($('dialog')).toBeNull();
    release(refusal(424, 'No answer from the machine'));
    await vi.waitFor(() => expect(toast()).toBe('Save machine state: No answer from the machine'));
    expect(done).toHaveBeenCalledTimes(1);
  });
});

test.each([
  ['mark', summary('s2'), '“State s2” is the reference now.'],
  ['unmark', GOOD, '“Good beam” is no longer the reference.'],
  ['delete', summary('s2'), '“State s2” is deleted.'],
])('a %s left before the answer still says how it ended', async (act, state, said) => {
  for (const [ended, expected] of [
    [null, said],
    [refusal(409, 'Not now.'), expect.stringMatching(/: Not now\.$/)],
  ]) {
    const { answer, release } = held();
    answers.reference = answers.delete = answer;
    done.mockClear();
    openStateMenu({ anchor, state, reference: GOOD, opener, done });
    $(`.ms-menu [data-act="${act}"]`).click();
    expect($('dialog').dataset.dialog).toBe(act);
    confirm().click();
    cancel().click();
    expect($('dialog')).toBeNull();
    expect(toast()).toBeUndefined();
    release(ended);
    await vi.waitFor(() => expect(toast()).toEqual(expected));
    expect(done).toHaveBeenCalledTimes(1);
    clearToasts();
  }
});

describe('the menu of a side', () => {
  const states = [summary('s2'), GOOD, summary('s0', { name: null, unusable: 'file gone' })];
  /** @param {Partial<Parameters<typeof openSideMenu>[0]>} [over] */
  function open(over = {}) {
    const pick = vi.fn();
    openSideMenu({
      anchor,
      shown: { side: 'reference', read: null, state: GOOD },
      other: 'now',
      states,
      archive: status().archive,
      pick,
      ...over,
    });
    return pick;
  }
  /** @param {string} side */
  const item = (side) => $(`[data-side="${side}"]`);

  test('offers the states that can be read and starts at the shown one', () => {
    const pick = open();
    const items = [...document.querySelectorAll('.ms-menu [data-side]')];
    expect(items.map((each) => each.getAttribute('data-side'))).toEqual([
      'now',
      'state:s2',
      'state:s1',
    ]);
    expect(item('state:s1').getAttribute('aria-checked')).toBe('true');
    expect(text(item('state:s1'))).toMatch(/^Good beamreference.*2026.* · live$/);
    expect(document.activeElement).toBe(item('state:s1'));
    item('state:s2').click();
    expect(pick).toHaveBeenCalledWith('state:s2');
    expect($('.ms-menu').hidden).toBe(true);
    expect(document.activeElement).toBe(anchor);
  });

  test('offers now unless the other side is now, and says so', () => {
    const pick = open();
    expect(text(item('now'))).toBe('Nowthe other side is now');
    item('now').click();
    expect(pick).not.toHaveBeenCalled();
    expect($('.ms-menu').hidden).toBe(false);
    closeDialogs();
    const free = open({ other: 'state:s2' });
    item('now').click();
    expect(free).toHaveBeenCalledWith('now');
  });

  test('takes a past time on the facility clock', () => {
    const pick = open();
    const input = $('.ms-menu input');
    expect(input.value).toBe('2026-06-30T13:00:00');
    expect(text($('.ms-at label'))).toBe('Archiver at a past time (PDT)');
    input.value = '2026-01-15T08:30';
    input.dispatchEvent(new Event('input', { bubbles: true }));
    expect(text($('.ms-at label'))).toBe('Archiver at a past time (PST)');
    $('.ms-at button').click();
    expect(pick).toHaveBeenCalledWith('at:2026-01-15T16:30:00Z');
  });

  test('keeps the later of two moments the clock shows alike, while the time is unchanged', () => {
    const LATER = '2026-11-01T09:30:00Z';
    /** @type {any} */
    const shown = { side: `at:${LATER}`, read: null, state: null };
    const zone = () => text($('.ms-zone'));
    /** @param {string} value */
    const type = (value) => {
      const input = $('.ms-menu input');
      input.value = value;
      input.dispatchEvent(new Event('input', { bubbles: true }));
    };
    let pick = open({ shown });
    const filled = $('.ms-menu input').value;
    expect(filled).toMatch(/^2026-11-01T01:30/);
    expect(zone()).toBe('PST');
    $('.ms-at button').click();
    expect(pick).toHaveBeenCalledWith(`at:${LATER}`);

    pick = open({ shown });
    type('2026-11-01T01:45');
    expect(zone()).toBe('PDT');
    type(filled);
    expect(zone()).toBe('PST');
    $('.ms-at button').click();
    expect(pick).toHaveBeenCalledWith(`at:${LATER}`);
  });

  test('a typed time the clock shows twice is the earlier one, and the zone says so', () => {
    const pick = open();
    const input = $('.ms-menu input');
    input.value = '2026-11-01T01:30';
    input.dispatchEvent(new Event('input', { bubbles: true }));
    expect(text($('.ms-zone'))).toBe('PDT');
    $('.ms-at button').click();
    expect(pick).toHaveBeenCalledWith('at:2026-11-01T08:30:00Z');
  });

  test('says when the time is not complete', () => {
    const pick = open();
    $('.ms-menu input').value = '';
    $('.ms-at button').click();
    expect(pick).not.toHaveBeenCalled();
    expect(text($('.ms-at [role="alert"]'))).toBe('Enter a date and a time.');
  });

  test('has the reason in place of a past time where there is none', () => {
    open({ archive: { available: false, reason: 'No archiver.' } });
    expect($('.ms-menu input')).toBeNull();
    expect($('.ms-menu').textContent).toContain('No archiver.');
  });

  test('closes on a second press of its button', () => {
    open();
    open();
    expect($('.ms-menu').hidden).toBe(true);
    open();
    expect(document.querySelectorAll('.ms-menu')).toHaveLength(1);
    expect($('.ms-menu').hidden).toBe(false);
  });
});

describe('the actions of a saved state', () => {
  /** @param {ReturnType<typeof summary>} state @param {any} [reference] */
  const open = (state, reference = GOOD) =>
    openStateMenu({ anchor, state, reference, opener, done });
  /** @param {string} act */
  const item = (act) => $(`.ms-menu [data-act="${act}"]`);

  test('mark it as the reference, after the dialog names both', async () => {
    open(summary('s2'));
    expect(document.activeElement).toBe(item('mark'));
    item('mark').click();
    expect($('.ms-menu')).toBeNull();
    expect($('dialog').textContent).toContain('“State s2” becomes the reference for every login.');
    expect($('dialog').textContent).toContain('“Good beam” is the reference now.');
    confirm().click();
    await vi.waitFor(() => expect($('dialog')).toBeNull());
    expect(sent).toEqual([{ route: 'reference', body: { id: 's2' } }]);
    expect(done).toHaveBeenCalledTimes(1);
  });

  test('take the mark away', async () => {
    open(GOOD);
    expect(item('mark')).toBeNull();
    item('unmark').click();
    expect($('dialog').textContent).toContain('No state is the reference then.');
    confirm().click();
    await vi.waitFor(() => expect($('dialog')).toBeNull());
    expect(sent).toEqual([{ route: 'reference', body: { id: 's1', marked: false } }]);
  });

  test('take no mark from another state that has it by then', async () => {
    const said = "This state is not the reference; 'State s2' is marked now";
    answers.reference = refusal(409, said);
    open(GOOD);
    item('unmark').click();
    confirm().click();
    await vi.waitFor(() => expect(alert()).toBe(said));
    expect(done).toHaveBeenCalledTimes(1);
  });

  test('delete it only after a dialog that names it', async () => {
    open(summary('s2'));
    item('delete').click();
    expect(sent).toEqual([]);
    expect($('dialog').textContent).toMatch(/“State s2” of .*2026.* is deleted for every login\./);
    expect(document.activeElement).toBe(cancel());
    confirm().click();
    await vi.waitFor(() => expect($('dialog')).toBeNull());
    expect(sent).toEqual([{ route: 'delete', body: { id: 's2' } }]);
    expect(done).toHaveBeenCalledTimes(1);
  });

  test('do not delete the reference, and say why', () => {
    open(GOOD);
    expect(item('delete').getAttribute('aria-disabled')).toBe('true');
    expect(text(item('delete'))).toBe(
      'Delete…This state is the reference. Mark another one, or none, first.'
    );
    item('delete').click();
    expect($('dialog')).toBeNull();
  });

  test('show a refusal in the dialog', async () => {
    const said = 'This state is the reference; mark another one, or none, before deleting it';
    answers.delete = refusal(409, said);
    open(summary('s2'));
    item('delete').click();
    confirm().click();
    await vi.waitFor(() => expect(alert()).toBe(said));
    expect(text(confirm())).toBe('Delete');
    expect(confirm().hasAttribute('aria-disabled')).toBe(false);
  });

  test('of a state that cannot be read are its deletion alone, by its id', () => {
    open(summary('s0', { name: null, at: null, unusable: 'file gone' }));
    expect(item('mark')).toBeNull();
    item('delete').click();
    expect($('dialog').textContent).toContain('“s0” is deleted for every login.');
  });
});

test('every name, reason and refusal is escaped', async () => {
  const bad = summary(BAD, { name: BAD });
  const reference = summary('r', { name: BAD, reference: true });
  const clean = () => expect($('img')).toBeNull();
  openSaveDialog({ count: 1, moments: [BAD], reference, opener, done });
  clean();
  answers.states = refusal(409, BAD);
  $('[name="name"]').value = 'New';
  confirm().click();
  await vi.waitFor(() => expect(alert()).toBe(BAD));
  clean();
  openSideMenu({
    anchor,
    shown: null,
    other: null,
    states: [bad],
    archive: { available: false, reason: BAD },
    pick: vi.fn(),
  });
  expect($('.ms-menu [data-side^="state:"]').dataset.side).toBe(`state:${BAD}`);
  clean();
  for (const [act, state] of /** @type {const} */ ([
    ['mark', bad],
    ['unmark', reference],
    ['delete', bad],
  ])) {
    closeDialogs();
    openStateMenu({ anchor: opener(), state, reference, opener, done });
    clean();
    $(`.ms-menu [data-act="${act}"]`).click();
    expect($('dialog').dataset.dialog).toBe(act);
    expect($('dialog').textContent).toContain(BAD);
    clean();
  }
});
