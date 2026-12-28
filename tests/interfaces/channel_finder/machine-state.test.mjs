// @ts-check
/**
 * The Machine state view (machine-state.js): what it opens with, what it reads
 * when, its states, and its controls. The toolbar is index.html's; the answers
 * are machine-state-answers.mjs's.
 *   npx vitest run tests/interfaces/channel_finder/machine-state.test.mjs
 */

import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { afterEach, describe, expect, test, vi } from 'vitest';

import { cell, comparison, counts, row, status, summary } from './machine-state-answers.mjs';

const JS = '../../../src/osprey/interfaces/channel_finder/static/js';
const APP = '/u/a/panel/machine-state/api/';

const PANEL_HTML = (() => {
  const html = readFileSync(
    join(import.meta.dirname, '../../../src/osprey/interfaces/channel_finder/static/index.html'),
    'utf8'
  );
  const match = html.match(/<div class="cf-panel"[\s\S]*<\/main>/);
  if (!match) throw new Error('index.html carries no panel root');
  return `${match[0]}</div>`;
})();

const ROWS = [row('T:1'), row('T:2'), row('L:1', { system: 'Linac RF' })];
/** One difference more than are shown with every system open. */
const MANY = Array.from({ length: 41 }, (_, i) =>
  row(`C:${i}`, { system: i < 20 ? 'Timing' : 'Linac RF' })
);
const REFERENCE = [summary('s2'), summary('s1', { name: 'Good beam', reference: true })];

/** @type {(() => void)|null} */
let unmount = null;

afterEach(() => {
  unmount?.();
  unmount = null;
  vi.useRealTimers();
  vi.unstubAllGlobals();
  document.body.innerHTML = '';
  localStorage.clear();
  window.history.replaceState(null, '', '/');
});

/** A refusal of the application. @param {number} code @param {string} detail */
const refusal = (code, detail) =>
  new Response(JSON.stringify({ detail }), {
    status: code,
    headers: { 'Content-Type': 'application/json' },
  });

/**
 * Mount the view against an application whose answers `app` holds; a test
 * changes them there. `asked` is every request, the comparisons by their query.
 * @param {{
 *   status?: any, states?: any, compare?: any, params?: any, directory?: any,
 * }} [setup]
 */
async function mount({ params = {}, directory = null, ...answers } = {}) {
  window.history.replaceState(null, '', '/u/a/panel/channel-finder/?embedded=true');
  document.body.innerHTML = PANEL_HTML;
  const app = { status: status(), states: REFERENCE, compare: comparison(ROWS), ...answers };
  /** @type {string[]} */
  const asked = [];
  vi.stubGlobal(
    'fetch',
    vi.fn(async (/** @type {string} */ url, /** @type {RequestInit} */ opts = {}) => {
      opts.signal?.throwIfAborted();
      const { pathname, search } = new URL(url, 'http://host');
      const route = pathname.replace(APP, '');
      asked.push(route === 'compare' ? decodeURIComponent(search) : route);
      const held = app[/** @type {keyof typeof app} */ (route)];
      const answer = await (typeof held === 'function' ? held() : held);
      if (answer instanceof Response) return answer.clone();
      return Response.json(answer ?? { sections: [] });
    })
  );
  vi.resetModules();
  const { state } = await import(`${JS}/state.js`);
  state.directory = directory;
  const routes = vi.fn();
  state.on('replaceRoute', routes);
  const module = await import(`${JS}/machine-state.js`);
  const container = /** @type {HTMLElement} */ (document.getElementById('view-container'));
  module.mountMachineState(container, params);
  unmount = module.unmountMachineState;
  return { app, asked, routes, container, module };
}

/** The comparisons asked for. @param {string[]} asked */
const compared = (asked) => asked.filter((each) => each.startsWith('?'));

/** @param {string} selector */
const $ = (selector) => /** @type {HTMLElement|null} */ (document.querySelector(selector));
const channels = () =>
  [.../** @type {NodeListOf<HTMLElement>} */ (document.querySelectorAll('tr[data-name]'))].map(
    (each) => each.dataset.name
  );
const message = () => $('.alarms-state:not([hidden]) .osprey-state-message')?.textContent;
const detail = () => $('.alarms-state:not([hidden]) .osprey-state-detail')?.textContent;

/** @param {string} selector */
function press(selector) {
  const target = $(selector);
  if (!target) throw new Error(`nothing at ${selector}`);
  target.click();
}

const drawn = () => vi.waitFor(() => expect($('.alarms-table')).not.toBeNull());

/** Let every answer that is ready land. */
const settled = () => new Promise((resolve) => setTimeout(resolve, 0));

describe('opening', () => {
  test('compares the reference with now and states it in the address', async () => {
    const { asked, routes } = await mount();
    expect(message()).toBe('Reading the machine states');
    await drawn();
    expect(asked).toEqual(['status', 'states', '?a=reference&b=now']);
    expect(routes).toHaveBeenLastCalledWith({
      view: 'machine-state',
      params: { a: 'reference', b: 'now' },
    });
    expect(channels()).toEqual(['T:1', 'T:2', 'L:1']);
    expect($('#cf-result-count')?.textContent).toBe('3 of 3 differ');
    expect($('[data-state="s1"]')?.getAttribute('aria-pressed')).toBe('true');
  });

  test('takes the newest state that can be read where none is marked', async () => {
    const states = [summary('s3', { unusable: 'file gone' }), summary('s2'), summary('s1')];
    const { asked } = await mount({ states });
    await drawn();
    expect(compared(asked)).toEqual(['?a=state:s2&b=now']);
  });

  test('takes the sides, the systems and the group of a link', async () => {
    const params = {
      a: 'state:s2',
      b: 'at:2026-06-30T20:00:00Z',
      system: ['Timing'],
      show: 'same',
    };
    const answer = comparison([row('T:1'), row('T:9', { result: 'same' })]);
    const { asked, routes } = await mount({ params, compare: answer });
    await drawn();
    expect(compared(asked)).toEqual(['?a=state:s2&b=at:2026-06-30T20:00:00Z&system=Timing']);
    expect(routes).toHaveBeenLastCalledWith({ view: 'machine-state', params });
    expect(channels()).toEqual(['T:9']);

    press('[data-action="all-systems"]');
    await vi.waitFor(() =>
      expect(compared(asked)[1]).toBe('?a=state:s2&b=at:2026-06-30T20:00:00Z')
    );
  });

  test('of a link with an unknown group shows what differs', async () => {
    await mount({ params: { a: 'reference', b: 'now', show: 'nonsense' } });
    await drawn();
    expect($('[data-group="different"]')?.getAttribute('aria-pressed')).toBe('true');
  });

  test('with many differences closes the systems, and a press opens one', async () => {
    await mount({ compare: comparison(MANY) });
    await drawn();
    expect(channels()).toEqual([]);
    press('.ms-fold');
    expect(channels()).toHaveLength(20);
    expect($('.ms-fold')?.getAttribute('aria-expanded')).toBe('true');
    press('.ms-sys td:last-child');
    expect(channels()).toEqual([]);
  });
});

describe('what the view says without a comparison', () => {
  test('no state is saved yet', async () => {
    const { asked } = await mount({ states: [] });
    await vi.waitFor(() => expect(message()).toBe('No saved state to compare with'));
    expect(detail()).toBe('Save the state now, or compare with a past time from the archiver.');
    expect(compared(asked)).toEqual([]);
    expect(/** @type {HTMLButtonElement} */ ($('[data-action="save"]')).disabled).toBe(false);
  });

  test('no state is saved yet and there are no past times', async () => {
    const archive = { available: false, reason: 'No archiver.' };
    await mount({ states: [], status: status({ archive }) });
    await vi.waitFor(() => expect(detail()).toBe('Save the state now.'));
  });

  test("the login is not on the real machine, in the application's words", async () => {
    const reason = 'Machine states exist for the real machine only.';
    const { asked } = await mount({ status: status({ available: false, reason }) });
    await vi.waitFor(() => expect(message()).toBe('Machine states are not available'));
    expect(detail()).toBe(reason);
    expect(asked).toEqual(['status']);
    const buttons = [
      .../** @type {NodeListOf<HTMLButtonElement>} */ (document.querySelectorAll('.ms button')),
    ];
    expect(buttons.filter((each) => !each.disabled)).toEqual([]);
    expect(buttons.length).toBeGreaterThan(0);
  });

  test('the archiver does not answer, and Retry asks again', async () => {
    const params = { a: 'at:2026-06-30T20:00:00Z', b: 'now' };
    const { app, asked } = await mount({ params, compare: refusal(424, 'No answer.') });
    await vi.waitFor(() => expect(message()).toBe('The comparison cannot be read'));
    expect(detail()).toBe('No answer.');
    app.compare = comparison(ROWS);
    press('.alarms-state button');
    await drawn();
    expect(compared(asked)).toHaveLength(2);
    expect($('.alarms-state')?.hidden).toBe(true);
  });

  test('the application does not answer, and Retry asks again', async () => {
    const { app } = await mount({ status: new Response('', { status: 502 }) });
    await vi.waitFor(() => expect(message()).toBe('The machine states cannot be read'));
    expect(detail()).toBe('The machine-state service does not answer.');
    app.status = status();
    press('.alarms-state button');
    await drawn();
  });

  test('nothing differs', async () => {
    const rows = [
      row('S:1', { result: 'same' }),
      row('S:2', { result: 'no_value', b: cell({ missing: 'no_answer' }) }),
    ];
    const answer = comparison(rows, { counts: counts({ same: 1, no_answer: 1 }) });
    await mount({ compare: answer });
    await vi.waitFor(() =>
      expect($('.alarms-list')?.textContent).toContain('No setting or switch differs')
    );
    expect($('.alarms-list')?.textContent).toContain(
      '1 of 2 channels could not be compared: 1 no answer.'
    );
    expect($('.alarms-inspector')?.hidden).toBe(true);
  });

  test('no setting was compared, though a reading was', async () => {
    const missing = cell({ missing: 'not_archived' });
    const rows = [
      row('S:1', { result: 'no_value', a: missing }),
      row('S:2', { result: 'no_value', a: missing, kind: 'switch' }),
      row('R:1', { result: 'same', kind: 'reading' }),
    ];
    await mount({ compare: comparison(rows, { counts: counts({ same: 1, not_archived: 2 }) }) });
    await vi.waitFor(() =>
      expect($('.alarms-list')?.textContent).toContain('No setting or switch could be compared')
    );
    expect($('.alarms-list')?.textContent).not.toContain('differs');
  });
});

describe('while the view is open', () => {
  test('a switch of machine shows, and back on it the machine is read again', async () => {
    vi.useFakeTimers();
    const { app, asked, module } = await mount();
    await vi.waitFor(() => expect($('.alarms-table')).not.toBeNull());
    app.status = status({ available: false, reason: 'Stand-in.' });
    await vi.advanceTimersByTimeAsync(module.POLL_MS);
    expect(detail()).toBe('Stand-in.');
    expect($('.alarms-body')?.hidden).toBe(true);
    app.status = status();
    await vi.advanceTimersByTimeAsync(module.POLL_MS);
    expect(message()).toBeUndefined();
    expect(compared(asked)).toHaveLength(2);
  });

  test('a state saved elsewhere joins the list, without a read of the machine', async () => {
    vi.useFakeTimers();
    const { app, asked, module } = await mount();
    await vi.waitFor(() => expect($('.alarms-table')).not.toBeNull());
    app.states = [summary('s3'), ...REFERENCE];
    await vi.advanceTimersByTimeAsync(module.POLL_MS);
    expect($('[data-state="s3"]')).not.toBeNull();
    expect(compared(asked)).toHaveLength(1);
  });

  test('the first state saved is compared', async () => {
    vi.useFakeTimers();
    const { app, asked, module } = await mount({ states: [] });
    await vi.waitFor(() => expect(message()).toBe('No saved state to compare with'));
    app.states = [summary('s1')];
    await vi.advanceTimersByTimeAsync(module.POLL_MS);
    expect(compared(asked)).toEqual(['?a=state:s1&b=now']);
  });

  test('a moved reference mark leaves the rows with the state they were compared with', async () => {
    vi.useFakeTimers();
    const { app, asked, module } = await mount();
    await vi.waitFor(() => expect($('.alarms-table')).not.toBeNull());
    expect($('.ms-moved')).toBeNull();
    const pressed = () =>
      [...document.querySelectorAll('.ms-st-main[aria-pressed="true"]')].map(
        (each) => /** @type {HTMLElement} */ (each).dataset.state
      );
    app.states = [summary('s2', { reference: true }), summary('s1', { name: 'Good beam' })];
    await vi.advanceTimersByTimeAsync(module.POLL_MS);
    expect(pressed()).toEqual(['s1']);
    expect($('[data-action="pick-a"]')?.textContent).toContain('Good beam');
    expect($('.ms-moved')?.textContent).toBe(
      'The reference is now “State s2”. The rows are compared with “Good beam”.'
    );
    expect(compared(asked)).toHaveLength(1);

    app.states = [summary('s2'), summary('s1', { name: 'Good beam' })];
    await vi.advanceTimersByTimeAsync(module.POLL_MS);
    expect($('.ms-moved')?.textContent).toContain('No state is marked as the reference now.');

    app.states = [summary('s2', { reference: true }), summary('s1', { name: 'Good beam' })];
    const { a } = comparison([]);
    app.compare = comparison(ROWS, { a: { ...a, name: 'State s2' } });
    press('[data-action="read"]');
    await vi.waitFor(() => expect(pressed()).toEqual(['s2']));
    expect($('.ms-moved')).toBeNull();
  });

  test('nothing is asked while the page is hidden', async () => {
    vi.useFakeTimers();
    const { asked, module } = await mount();
    await vi.waitFor(() => expect($('.alarms-table')).not.toBeNull());
    const before = asked.length;
    const hidden = vi.spyOn(document, 'hidden', 'get').mockReturnValue(true);
    await vi.advanceTimersByTimeAsync(3 * module.POLL_MS);
    expect(asked).toHaveLength(before);
    hidden.mockRestore();
    document.dispatchEvent(new Event('visibilitychange'));
    expect(asked).toHaveLength(before + 1);
  });

  test('one lost answer leaves the comparison to come back', async () => {
    vi.useFakeTimers();
    const { app, asked, module } = await mount();
    await vi.waitFor(() => expect($('.alarms-table')).not.toBeNull());
    app.status = new Response('', { status: 502 });
    await vi.advanceTimersByTimeAsync(module.POLL_MS);
    expect(message()).toBe('The machine states cannot be read');
    app.status = status();
    await vi.advanceTimersByTimeAsync(module.POLL_MS);
    expect(message()).toBeUndefined();
    expect(channels()).toHaveLength(3);
    expect(compared(asked)).toHaveLength(1);
  });

  test('a poll keeps the focus and the markup', async () => {
    vi.useFakeTimers();
    const { module } = await mount();
    await vi.waitFor(() => expect($('.alarms-table')).not.toBeNull());
    const shown = $('tr[data-name="T:2"]');
    shown?.focus();
    await vi.advanceTimersByTimeAsync(module.POLL_MS);
    expect(document.activeElement).toBe(shown);
  });
});

describe('the sides', () => {
  test('a saved state takes the side that is not now', async () => {
    const { asked } = await mount({ params: { a: 'now', b: 'state:s1' } });
    await drawn();
    press('[data-state="s2"]');
    await vi.waitFor(() => expect(compared(asked)[1]).toBe('?a=now&b=state:s2'));
  });

  test('are swapped, and named as asked for until they are read', async () => {
    const { app, asked, routes } = await mount();
    await drawn();
    app.compare = new Promise(() => {});
    press('[data-action="swap"]');
    expect(message()).toBe('Reading 640 channels');
    expect($('[data-action="pick-b"]')?.textContent).toContain('Good beam');
    expect(routes).toHaveBeenLastCalledWith({
      view: 'machine-state',
      params: { a: 'now', b: 'reference' },
    });
    await vi.waitFor(() => expect(compared(asked)[1]).toBe('?a=now&b=reference'));
  });

  test('of two comparisons asked for, the later one is shown', async () => {
    const { app } = await mount();
    await drawn();
    /** @type {((value: any) => void)[]} */
    const release = [];
    app.compare = () => new Promise((resolve) => release.push(resolve));
    press('[data-state="s2"]');
    press('[data-state="s1"]');
    await vi.waitFor(() => expect(release).toHaveLength(2));
    release[1](comparison([row('LATER')]));
    release[0](comparison([row('EARLIER')]));
    await vi.waitFor(() => expect(channels()).toEqual(['LATER']));
    await settled();
    expect(channels()).toEqual(['LATER']);
  });

  test('Read again keeps the rows and the focus until the answer', async () => {
    const { app, asked } = await mount();
    await drawn();
    /** @type {(value: any) => void} */
    let release = () => {};
    app.compare = new Promise((resolve) => {
      release = resolve;
    });
    $('[data-action="read"]')?.focus();
    press('[data-action="read"]');
    expect(channels()).toHaveLength(3);
    expect($('[data-action="read"]')?.getAttribute('aria-disabled')).toBe('true');
    press('[data-action="read"]');
    expect(compared(asked)).toHaveLength(2);
    release(comparison([row('T:1')]));
    await vi.waitFor(() => expect(channels()).toEqual(['T:1']));
    expect($('[data-action="read"]')?.hasAttribute('aria-disabled')).toBe(false);
    expect(document.activeElement).toBe($('[data-action="read"]'));
  });
});

describe('the rows', () => {
  test('a tile shows its group and states it in the address', async () => {
    const silent = row('S:1', { result: 'no_value', b: cell({ missing: 'no_answer' }) });
    const { routes } = await mount({ compare: comparison([...ROWS, silent]) });
    await drawn();
    press('[data-group="no_answer"]');
    expect(channels()).toEqual(['S:1']);
    expect(routes).toHaveBeenLastCalledWith({
      view: 'machine-state',
      params: { a: 'reference', b: 'now', show: 'no_answer' },
    });
    press('[data-group="not_archived"]');
    expect($('.alarms-list')?.textContent).toContain('No channels here');
  });

  test('the filter narrows them, opens what is left, and clears', async () => {
    await mount({ compare: comparison(MANY) });
    await drawn();
    const input = /** @type {HTMLInputElement} */ ($('#cf-search'));
    expect(input.disabled).toBe(false);
    input.value = 'c:40';
    input.dispatchEvent(new Event('input'));
    expect(channels()).toEqual(['C:40']);
    input.value = 'nothing';
    input.dispatchEvent(new Event('input'));
    expect($('.alarms-list')?.textContent).toContain('No channel matches the filter');
    press('.alarms-list button');
    expect(input.value).toBe('');
    expect(document.querySelectorAll('.ms-sys')).toHaveLength(2);
  });

  test('a press or Enter selects one and shows its details', async () => {
    await mount();
    await drawn();
    const name = () => $('.alarms-insp-name')?.textContent;
    expect(name()).toBe('T:1');
    press('tr[data-name="L:1"]');
    expect(name()).toBe('L:1');
    const second = $('tr[data-name="T:2"]');
    second?.focus();
    second?.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
    expect(name()).toBe('T:2');
    expect(document.activeElement).toBe($('tr[data-name="T:2"]'));
  });

  test('have a channel page and a last write only where the directory has them', async () => {
    const read = (/** @type {string[]} */ asked) =>
      asked.filter((each) => each.startsWith('/api/directory/channel/'));
    const without = await mount();
    await drawn();
    expect($('.ms a')).toBeNull();
    expect(read(without.asked)).toEqual([]);
    unmount?.();

    const directory = { label: 'Channels', configured_services: ['put_log'] };
    const { asked } = await mount({ directory });
    await drawn();
    await vi.waitFor(() => expect($('.alarms-inspector')?.textContent).toContain('not available'));
    expect(read(asked)).toEqual(['/api/directory/channel/T%3A1']);
    expect($('.ms-chan a')?.getAttribute('href')).toBe('#/channel/T%3A1');
    press('tr[data-name="T:2"]');
    press('tr[data-name="T:1"]');
    await settled();
    expect(read(asked)).toHaveLength(2);
  });
});

describe('the actions', () => {
  test('a side is chosen in its menu', async () => {
    const { asked } = await mount();
    await drawn();
    press('[data-action="pick-a"]');
    expect($('[data-side="now"]')?.getAttribute('aria-disabled')).toBe('true');
    expect($('[data-side="state:s1"]')?.getAttribute('aria-checked')).toBe('true');
    press('[data-side="state:s2"]');
    await vi.waitFor(() => expect(compared(asked)[1]).toBe('?a=state:s2&b=now'));
    press('[data-action="pick-b"]');
    press('.ms-at button');
    await vi.waitFor(() => expect(compared(asked)[2]).toMatch(/^\?a=state:s2&b=at:20\d\d-.*Z$/));
    expect($('[data-action="save"]')?.textContent).toBe('Save state…');
    press('[data-action="save"]');
    expect(document.querySelectorAll('dialog [name="at"]')).toHaveLength(2);
  });

  test('a saved state joins the list, without a read of the machine', async () => {
    const { app, asked } = await mount();
    await drawn();
    press('[data-action="save"]');
    expect($('dialog')?.textContent).toContain('640 channels');
    const name = /** @type {HTMLInputElement} */ ($('dialog [name="name"]'));
    name.value = 'New';
    app.states = [summary('s3', { name: 'New' }), ...REFERENCE];
    press('dialog [type="submit"]');
    await vi.waitFor(() => expect($('[data-state="s3"]')).not.toBeNull());
    expect($('dialog')).toBeNull();
    expect(document.activeElement).toBe($('[data-action="save"]'));
    expect(compared(asked)).toHaveLength(1);
  });

  test('a deleted state leaves the list, and the focus goes to Save', async () => {
    const { app, asked } = await mount();
    await drawn();
    press('[data-action="state-actions"][data-id="s2"]');
    press('[data-act="delete"]');
    app.states = REFERENCE.slice(1);
    press('dialog [type="submit"]');
    await vi.waitFor(() => expect($('[data-state="s2"]')).toBeNull());
    expect(asked).toContain('delete');
    expect($('dialog')).toBeNull();
    expect(document.activeElement).toBe($('[data-action="save"]'));
  });

  test('leaving the view closes its dialog and its menu', async () => {
    const { module } = await mount();
    await drawn();
    press('[data-action="save"]');
    module.unmountMachineState();
    expect($('dialog')).toBeNull();
  });
});

test('leaving gives the toolbar back and stops asking', async () => {
  vi.useFakeTimers();
  const { app, asked, module, container } = await mount();
  app.status = new Promise(() => {});
  module.unmountMachineState();
  await vi.advanceTimersByTimeAsync(3 * module.POLL_MS);
  expect(asked).toEqual(['status']);
  expect($('.alarms-table')).toBeNull();
  expect(container.querySelector('.ms')).not.toBeNull();
  expect(/** @type {HTMLInputElement} */ ($('#cf-search')).disabled).toBe(true);
  expect($('#cf-result-count')?.hidden).toBe(true);
});
