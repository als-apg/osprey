/**
 * Firing a trigger from the EVENTS panel (src/osprey/dispatch/dashboard.html).
 *
 * The page is one HTML file with a classic inline script, so the suite runs
 * that script as it ships over the page's own markup, with the dispatcher
 * stubbed at fetch. The design-system modules it imports stay pending: the
 * page draws without them until they arrive. Run:
 *   npx vitest run tests/dispatch/dashboard-fire.test.mjs
 */
import { readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';

import { afterEach, beforeEach, describe, expect, test, vi } from 'vitest';

const ROOT = resolve(import.meta.dirname, '../..');
const HTML = readFileSync(join(ROOT, 'src/osprey/dispatch/dashboard.html'), 'utf8');
const BODY = HTML.slice(HTML.indexOf('<body>') + '<body>'.length, HTML.indexOf('</body>'));
const SCRIPT_AT = BODY.lastIndexOf('<script>');
const MARKUP = BODY.slice(0, SCRIPT_AT);
const SCRIPT = BODY.slice(SCRIPT_AT + '<script>'.length, BODY.lastIndexOf('</script>')).replaceAll(
  'import(',
  'importModule('
);

const POLL_MS = 3000;

/**
 * One POST the page sent, left without an answer until the test gives one.
 * @typedef {{
 *   path: string,
 *   body: any,
 *   answer: (status: number, data?: unknown) => Promise<void>,
 *   drop: () => Promise<void>,
 * }} SentPost
 */

/** @type {{ triggers: any[], runs: any[] }} */
let dispatcher;
/** @type {SentPost[]} */
let posts;

/** @param {string} name @param {Record<string, unknown>} [more] */
function trigger(name, more = {}) {
  return {
    name,
    status: 'active',
    source: 'webhook',
    prompt: `Prompt of ${name}`,
    allowed_tools: [],
    source_config: {},
    ...more,
  };
}

/** @param {string} id @param {string} name */
function run(id, name) {
  return { run_id: id, trigger_name: name, status: 'completed', text_output: `Output of ${id}` };
}

/** @param {number} ms */
const pass = (ms) => vi.advanceTimersByTimeAsync(ms);
const poll = () => pass(POLL_MS);

/** Open the page at `query` and wait for its first state. @param {string} query */
async function open(query) {
  window.history.replaceState(null, '', `/dashboard${query}`);
  document.body.innerHTML = MARKUP;
  const pending = () => new Promise(() => {});
  new Function('importModule', SCRIPT)(pending);
  await pass(0);
}

/** @returns {HTMLTextAreaElement} */
function field() {
  const found = document.querySelector('textarea');
  if (!found) throw new Error('the page shows no payload field');
  return found;
}

/**
 * A button of the view on screen; the other views stay in the document, hidden.
 * @param {string} label @param {ParentNode | null} [scope] @returns {HTMLButtonElement}
 */
function button(label, scope = document.querySelector('.view.on')) {
  const found = [...(scope?.querySelectorAll('button') ?? [])].find((b) => b.textContent === label);
  if (!found) throw new Error(`the page shows no "${label}" button`);
  return found;
}

/** Open one of the two lists from the toolbar. @param {'Activity' | 'Triggers'} label */
const openList = (label) => button(label, document.querySelector('#view-seg')).click();

/** The Triggers list's row of one trigger. @param {string} name @returns {HTMLElement} */
function row(name) {
  const rows = /** @type {HTMLElement[]} */ ([...document.querySelectorAll('.trigger-row')]);
  const found = rows.find((r) => r.querySelector('.trigger-name')?.textContent === name);
  if (!found) throw new Error(`the list shows no trigger ${name}`);
  return found;
}

/** Type like a person: into the focused field, over what it held. @param {string} text */
function type(text) {
  field().focus();
  field().value = text;
  field().dispatchEvent(new Event('input', { bubbles: true }));
}

/** @param {HTMLElement} target @param {KeyboardEventInit} init */
function press(target, init) {
  const event = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, ...init });
  target.dispatchEvent(event);
  return event;
}

const detailText = () => document.querySelector('#trigger-detail')?.textContent ?? '';
const toastText = () => document.querySelector('#toast')?.textContent ?? '';

beforeEach(() => {
  vi.useFakeTimers();
  localStorage.clear();
  sessionStorage.clear();
  posts = [];
  dispatcher = { triggers: [trigger('orbit-check'), trigger('save-report')], runs: [] };
  vi.stubGlobal(
    'fetch',
    vi.fn((/** @type {string} */ path, /** @type {RequestInit} */ init = {}) => {
      if (init.method !== 'POST') {
        const state = { pool: {}, timeline: {}, ...structuredClone(dispatcher) };
        return Promise.resolve(new Response(JSON.stringify(state)));
      }
      return new Promise((settle, reject) => {
        posts.push({
          path,
          body: JSON.parse(String(init.body)),
          answer: async (status, data) => {
            settle(new Response(data === undefined ? 'no JSON' : JSON.stringify(data), { status }));
            await pass(0);
          },
          drop: async () => {
            reject(new TypeError('Failed to fetch'));
            await pass(0);
          },
        });
      });
    })
  );
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe('the payload field', () => {
  test('keeps the text, the focus and the selection over polls, and Fire sends that text', async () => {
    localStorage.setItem(
      'dispatch-panel-recent-payloads:orbit-check',
      JSON.stringify(['{"step_mm": 0.1}'])
    );
    await open('?view=trigger&name=orbit-check');
    expect(field().value).toBe('{"step_mm": 0.1}');

    type('{"step_mm": 0.5}');
    field().setSelectionRange(3, 7);
    await poll();
    await poll();

    expect(field().value).toBe('{"step_mm": 0.5}');
    expect(document.activeElement).toBe(field());
    expect([field().selectionStart, field().selectionEnd]).toEqual([3, 7]);

    button('Fire').click();
    expect(posts.map((p) => [p.path, p.body.payload])).toEqual([
      ['/retry/orbit-check', { step_mm: 0.5 }],
    ]);
  });

  test('the facts and the runs around it stay current while it is edited', async () => {
    await open('?view=trigger&name=orbit-check');
    type('{"step_mm": 0.5}');

    dispatcher.triggers = [trigger('orbit-check', { prompt: 'A new prompt' })];
    dispatcher.runs = [run('run-1', 'orbit-check')];
    await poll();

    expect(detailText()).toContain('A new prompt');
    expect(detailText()).not.toContain('Prompt of orbit-check');
    expect(detailText()).toContain('Output of run-1');
    expect(detailText()).not.toContain('has not run yet');
    expect(document.querySelectorAll('#trigger-detail textarea')).toHaveLength(1);
    expect(field().value).toBe('{"step_mm": 0.5}');
  });

  test('a trigger disabled meanwhile turns Fire off and leaves the text', async () => {
    await open('?view=trigger&name=orbit-check');
    type('{"step_mm": 0.5}');

    dispatcher.triggers = [trigger('orbit-check', { status: 'disabled' })];
    await poll();
    expect(button('Fire').disabled).toBe(true);
    expect(field().value).toBe('{"step_mm": 0.5}');
    press(field(), { key: 'Enter', ctrlKey: true });
    button('Fire').click();
    expect(posts).toHaveLength(0);

    dispatcher.triggers = [trigger('orbit-check')];
    await poll();
    button('Fire').click();
    expect(posts.map((p) => p.body.payload)).toEqual([{ step_mm: 0.5 }]);
  });

  test('text typed for one trigger never shows in another', async () => {
    await open('?view=trigger&name=orbit-check');
    type('{"step_mm": 0.5}');

    openList('Triggers');
    row('save-report').click();
    await poll();
    expect(field().value).not.toContain('step_mm');

    button('Fire').click();
    expect(posts.map((p) => [p.path, p.body.payload])).toEqual([['/retry/save-report', {}]]);
  });

  test('a fired payload is offered again at once', async () => {
    await open('?view=trigger&name=orbit-check');
    type('{"step_mm": 0.5}');
    button('Fire').click();
    type('{"step_mm": 0.7}');

    const pill = /** @type {HTMLElement} */ (document.querySelector('.recent-row .pill'));
    pill.click();
    expect(field().value).toBe('{"step_mm": 0.5}');
  });
});

describe('one press starts one run', () => {
  /** @type {[string, string, string, () => void][]} */
  const places = [
    ['the trigger page', '?view=trigger&name=orbit-check', 'Fire', () => type('{"step_mm": 0.5}')],
    ['the trigger list', '?view=triggers', 'Fire', () => {}],
    ['the run page', '?view=run&id=run-1', '↻ Re-fire', () => {}],
  ];

  test.each(places)('a double click on %s fires once, also over a poll', async (...place) => {
    const [, query, label, prepare] = place;
    dispatcher.runs = [run('run-1', 'orbit-check')];
    await open(query);
    prepare();

    const pressed = button(label);
    pressed.click();
    pressed.click();
    button(label).click();
    await poll();
    expect(button(label).disabled).toBe(true);
    button(label).click();
    expect(posts).toHaveLength(1);

    // The answer ends the lock: a second, deliberate fire goes out.
    await posts[0].answer(202, { dispatched: true });
    expect(button(label).disabled).toBe(false);
    button(label).click();
    expect(posts).toHaveLength(2);
    expect(posts[1].body).toEqual(posts[0].body);
  });

  test('the shortcut and a click together fire once', async () => {
    await open('?view=trigger&name=orbit-check');
    type('{"step_mm": 0.5}');
    press(field(), { key: 'Enter', ctrlKey: true });
    button('Fire').click();
    press(field(), { key: 'Enter', metaKey: true });
    expect(posts).toHaveLength(1);
  });

  test('a key held down past the answer does not fire again', async () => {
    await open('?view=trigger&name=orbit-check');
    type('{"step_mm": 0.5}');
    press(field(), { key: 'Enter', ctrlKey: true });
    await posts[0].answer(202, { dispatched: true });

    press(field(), { key: 'Enter', ctrlKey: true, repeat: true });
    expect(posts).toHaveLength(1);
    // On the button the browser turns each repeat into a click, unless refused.
    expect(press(button('Fire'), { key: 'Enter', repeat: true }).defaultPrevented).toBe(true);
    expect(press(button('Fire'), { key: 'Enter' }).defaultPrevented).toBe(false);
  });

  test('the lock holds in every place that fires the trigger, and for that trigger only', async () => {
    dispatcher.runs = [run('run-1', 'orbit-check')];
    await open('?view=trigger&name=orbit-check');
    type('{}');
    button('Fire').click();

    openList('Triggers');
    expect(button('Fire', row('orbit-check')).disabled).toBe(true);
    expect(button('Fire', row('save-report')).disabled).toBe(false);

    openList('Activity');
    /** @type {HTMLElement} */ (document.querySelector('.run-row')).click();
    expect(button('↻ Re-fire').disabled).toBe(true);

    await posts[0].answer(202, { dispatched: true });
    expect(button('↻ Re-fire').disabled).toBe(false);
  });
});

test('Re-fire is off while the trigger is disabled, and says so', async () => {
  dispatcher.triggers = [trigger('orbit-check', { status: 'disabled' })];
  dispatcher.runs = [run('run-1', 'orbit-check')];
  await open('?view=run&id=run-1');
  expect(button('↻ Re-fire').disabled).toBe(true);
  expect(button('↻ Re-fire').title).toBe('Trigger is disabled');

  dispatcher.triggers = [trigger('orbit-check')];
  await poll();
  expect(button('↻ Re-fire').disabled).toBe(false);
});

describe('a fire that does not succeed', () => {
  test('a refusal says why, unlocks Fire and leaves the text', async () => {
    await open('?view=trigger&name=orbit-check');
    type('{"step_mm": 0.5}');
    button('Fire').click();
    await posts[0].answer(429, { detail: 'queue is full' });

    expect(toastText()).toBe('Fire failed: queue is full');
    expect(field().value).toBe('{"step_mm": 0.5}');
    button('Fire').click();
    expect(posts).toHaveLength(2);
  });

  /** @type {[string, (post: SentPost) => Promise<void>][]} */
  const lost = [
    ['a network error', (post) => post.drop()],
    ['a proxy that lost the dispatcher', (post) => post.answer(502)],
  ];
  test.each(lost)(
    '%s says that the result is not known, unlocks Fire and leaves the text',
    async (_, lose) => {
      vi.spyOn(console, 'error').mockImplementation(() => {});
      await open('?view=trigger&name=orbit-check');
      type('{"step_mm": 0.5}');
      button('Fire').click();
      await lose(posts[0]);

      expect(toastText()).toContain('not known');
      expect(toastText()).toContain('orbit-check');
      expect(toastText().toLowerCase()).not.toContain('fail');
      expect(field().value).toBe('{"step_mm": 0.5}');
      // Nothing is sent again by itself.
      await poll();
      expect(posts).toHaveLength(1);
      button('Fire').click();
      expect(posts).toHaveLength(2);
    }
  );
});
