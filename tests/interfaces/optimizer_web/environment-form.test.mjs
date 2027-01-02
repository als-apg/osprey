/**
 * Tests for the environments' dialog (environment-form.js) and its way in from
 * the empty screen and the toolbar: the real panel on its index.html with a
 * stubbed sidecar. When a channel is asked for and which answer it shows;
 * create, change, copy and delete; where a refusal shows; and what a session
 * without admin rights sees. The rows of the form and the entries of the list
 * have their own files (environment-fields.test.mjs, environment-list.test.mjs).
 */

import { readFileSync } from 'node:fs';
import { cwd } from 'node:process';

import { afterEach, beforeEach, describe, expect, test, vi } from 'vitest';

import { DEFAULT_DEBOUNCE_MS } from '../../../src/osprey/interfaces/design_system/static/js/channel-combobox.js';
import { createApi } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/api-client.js';
import { ASK_AFTER_MS } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/environment-form.js';
import { createPanel } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/panel.js';

const INDEX = `${cwd()}/src/osprey/interfaces/optimizer_web/panels/optimizer/index.html`;

/** @param {Record<string, unknown>} [over] */
const limits = (over = {}) => ({
  state: 'known',
  low: 0,
  high: 10,
  largest_step: null,
  writable: true,
  reason: null,
  ...over,
});

const NO_LIMITS = limits({ state: 'none', low: null, high: null });

/** @param {string} name  @param {Record<string, unknown>} [over] */
const info = (name, over = {}) => ({
  id: `id-${name}`,
  revision: 'r1',
  name,
  display_name: '',
  description: null,
  valid: true,
  error: null,
  source: 'stored',
  ...over,
});

/** The sidecar: what each request answers, and every request it saw. */
function world() {
  const w = {
    session: /** @type {any} */ ({ owner: 'ann', admin: true, admins: ['ann'] }),
    environments: /** @type {any[]} */ ([]),
    /** The status `GET environments` answers. */
    listStatus: 200,
    /** Held: the next `GET environments` waits for it. */
    listHeld: /** @type {Promise<void>|null} */ (null),
    /** `<target> <channel>` or `<channel>`: its limits; else none known. */
    limits: /** @type {Record<string, any>} */ ({}),
    /** What a channel reads; one that is missing does not answer. */
    values: /** @type {Record<string, any>} */ ({}),
    content: /** @type {Record<string, any>} */ ({}),
    channels: /** @type {string[]|null} */ (null),
    /** What the next change answers instead of being made. */
    refusal: /** @type {{ status: number, detail: any }|null} */ (null),
    leftOut: /** @type {string[]} */ ([]),
    calls:
      /** @type {{ method: string, path: string, query: URLSearchParams, body: any }[]} */ ([]),
  };
  /** @param {unknown} body  @param {number} [status] */
  const reply = (body, status = 200) =>
    new Response(status === 204 ? null : JSON.stringify(body), { status });
  /** @type {typeof fetch} */
  const fetchImpl = async (input, init) => {
    const url = new URL(String(input), 'http://panel');
    const method = init?.method || 'GET';
    const body = init?.body ? JSON.parse(String(init.body)) : null;
    const path = decodeURIComponent(url.pathname.slice(1));
    const query = url.searchParams;
    w.calls.push({ method, path, query, body });
    const names = query.getAll('names');
    if (path === 'relay/session') return reply(w.session);
    if (path === 'jobs/current') return reply({ job_id: null });
    if (path === 'environments') {
      if (w.listHeld) await w.listHeld;
      return w.listStatus === 200
        ? reply(w.environments)
        : reply({ detail: 'service down' }, w.listStatus);
    }
    if (path === 'environments/channels/states') {
      const of = (/** @type {string} */ n) =>
        w.limits[`${query.get('target')} ${n}`] ?? w.limits[n] ?? NO_LIMITS;
      return reply(Object.fromEntries(names.map((n) => [n, of(n)])));
    }
    if (path === 'environments/channels/readings') {
      const known = names.filter((n) => n in w.values);
      const silent = names.filter((n) => !(n in w.values));
      return reply({
        readings: Object.fromEntries(known.map((n) => [n, { value: w.values[n], units: 'A' }])),
        unanswered: Object.fromEntries(silent.map((n) => [n, 'timed out'])),
      });
    }
    if (path === 'channels' && w.channels) return reply(w.channels);
    const content = path.match(/^environments\/(.+)\/content$/);
    if (content && w.content[content[1]]) {
      return reply({ revision: 'r1', content: w.content[content[1]], error: null });
    }
    if (path.startsWith('relay/environments')) {
      if (w.refusal) return reply({ detail: w.refusal.detail }, w.refusal.status);
      const [, , id, copy] = path.split('/');
      if (method === 'DELETE') {
        w.environments = w.environments.filter((e) => e.id !== id);
        return reply(null, 204);
      }
      const made = info(body.name);
      w.environments = [...w.environments.filter((e) => e.id !== id || copy), made];
      if (copy) return reply({ environment: made, left_out: w.leftOut }, 201);
      const asked = [...Object.keys(body.variables), 'CHARGE'];
      const silent = asked.filter((n) => !(n in w.values));
      const unanswered = Object.fromEntries(silent.map((n) => [n, 'timed out']));
      return reply({ environment: made, unanswered }, method === 'POST' ? 201 : 200);
    }
    if (['jobs', 'results', 'models'].includes(path)) return reply([]);
    return reply({ detail: 'not found' }, 404);
  };
  return Object.assign(w, { fetchImpl });
}

/** Let the answers in flight and the pause after typing pass. */
const settle = () => vi.advanceTimersByTimeAsync(ASK_AFTER_MS + DEFAULT_DEBOUNCE_MS);

const $ = (/** @type {string} */ sel) => {
  const node = document.querySelector(sel);
  if (!node) throw new Error(`nothing at ${sel}`);
  return /** @type {HTMLElement & HTMLInputElement} */ (node);
};
const dialog = () => document.querySelector('[data-dialog="environments"]');
const text = () => dialog()?.textContent || '';

/** @param {string} sel  @param {string} value */
function type(sel, value) {
  $(sel).value = value;
  $(sel).dispatchEvent(new Event('input', { bubbles: true }));
}

/** @param {(w: ReturnType<typeof world>) => void} [setUp] */
async function boot(setUp) {
  const w = world();
  setUp?.(w);
  const panel = createPanel({ api: createApi({ prefix: '', fetchImpl: w.fetchImpl }) });
  await panel.boot();
  await settle();
  return { w, panel };
}

/** The form of a new environment, with the target picked. */
async function newForm(/** @type {(w: ReturnType<typeof world>) => void} */ setUp = () => {}) {
  const booted = await boot(setUp);
  booted.panel.actions.openEnvironments('new');
  $('#opt-env-target-va').click();
  await settle();
  return booted;
}

/** Fill the form with one knob and one measurement that can be saved. */
async function fill() {
  type('#opt-env-name', 'steering');
  type('#opt-env-k1-channel', 'H:SP');
  type('#opt-env-k1-min', '1');
  type('#opt-env-k1-max', '2');
  type('#opt-env-k1-step', '0.1');
  type('#opt-env-m2-channel-0', 'CHARGE');
  await settle();
}

const changes = (/** @type {ReturnType<typeof world>} */ w) =>
  w.calls.filter((c) => c.path.startsWith('relay/environments'));

beforeEach(() => {
  vi.useFakeTimers();
  const html = readFileSync(INDEX, 'utf8');
  document.body.innerHTML = html
    .slice(html.indexOf('<body>') + 6, html.indexOf('</body>'))
    .replace(/<script[\s\S]*?<\/script>/g, '');
});

afterEach(() => {
  vi.useRealTimers();
  document.body.replaceChildren();
});

describe('what a channel shows', () => {
  test('a measurement is only read: limits do not apply, and none are asked for', async () => {
    const { w } = await newForm();
    type('#opt-env-m2-channel-0', 'CHARGE');
    await settle();
    expect($('[data-row="m2"] [data-limits]').dataset.limits).toBe('read-only');
    expect(w.calls.some((c) => c.path.endsWith('/states'))).toBe(false);
  });

  test('what it reads, or that it does not answer on this target', async () => {
    await newForm((w) => (w.values = { 'H:SP': 4.2 }));
    type('#opt-env-k1-channel', 'H:SP');
    type('#opt-env-m2-channel-0', 'GONE');
    await settle();
    expect($('[data-row="k1"] [data-read="value"]').textContent).toContain('4.2 A on Virtual');
    expect($('[data-row="m2"] [data-read="none"]').textContent).toContain('timed out');
  });

  test('nothing is asked or said before a target is picked; another target is asked anew', async () => {
    const { w, panel } = await boot((w) => {
      w.limits = { 'live X': limits({ state: 'refused', reason: 'not here' }), X: limits() };
    });
    panel.actions.openEnvironments('new');
    type('#opt-env-k1-channel', 'X');
    await settle();
    expect(w.calls.some((c) => c.path.includes('channels/'))).toBe(false);
    expect(dialog()?.querySelector('[data-limits]')).toBeNull();
    $('#opt-env-target-va').click();
    await settle();
    expect($('[data-limits]').dataset.limits).toBe('known');
    $('#opt-env-target-live').click();
    expect(dialog()?.querySelector('[data-limits]')).toBeNull();
    await settle();
    expect($('[data-limits]').dataset.limits).toBe('refused');
  });

  test('"Check again" asks for the same channels once more', async () => {
    const { w } = await newForm((w) => (w.limits.X = limits({ state: 'unreadable' })));
    type('#opt-env-k1-channel', 'X');
    await settle();
    w.limits.X = limits();
    $('#opt-env-check').click();
    await settle();
    expect($('[data-limits]').dataset.limits).toBe('known');
  });

  test('limits that could not be asked for are never "no known limits"', async () => {
    const { panel } = await boot();
    vi.spyOn(panel.actions, 'channelStates');
    panel.actions.openEnvironments('new');
    $('#opt-env-target-va').click();
    type('#opt-env-k1-channel', 'X');
    vi.mocked(panel.actions.channelStates).mockResolvedValue(
      /** @type {any} */ ({ ok: false, data: null, error: 'service down' })
    );
    await settle();
    expect(dialog()?.querySelector('[data-limits]')).toBeNull();
    expect(text()).toContain('service down');
  });
});

test('suggestions come from the deployment’s channels; without a list typing still works', async () => {
  await newForm((w) => (w.channels = ['SR:H1:SP', 'SR:V1:SP']));
  type('#opt-env-k1-channel', 'H1');
  await settle();
  $('[data-row="k1"] .channel-combobox-item').click();
  await settle();
  expect($('#opt-env-k1-channel').value).toBe('SR:H1:SP');
  expect(text()).toContain('no known limits');
});

describe('a new environment', () => {
  test('two knobs and one measurement: saved, listed, and in the set-up behind it', async () => {
    const { w, panel } = await boot((w) => (w.values = { A: 10, B: 100, CHARGE: 1 }));
    panel.actions.newRun();
    await settle();
    $('#environments-btn').click();
    $('#opt-env-new').click();
    $('#opt-env-target-va').click();
    type('#opt-env-name', 'steering');
    type('#opt-env-k1-channel', 'A');
    $('#opt-env-add-knob').click();
    type('#opt-env-k3-channel', 'B');
    type('#opt-env-m2-channel-0', 'CHARGE');
    await settle();
    $('#opt-env-direction-MINIMIZE').click();
    $('#opt-env-save').click();
    await settle();
    const [sent] = changes(w);
    expect(sent).toMatchObject({ method: 'POST', path: 'relay/environments' });
    expect(sent.query.get('target')).toBe('va');
    expect(sent.body).toEqual({
      name: 'steering',
      variables: {
        A: { min: 9.5, max: 10.5, step_size: 0.05, units: 'A' },
        B: { min: 95, max: 105, step_size: 0.5, units: 'A' },
      },
      observables: { CHARGE: { channel: 'CHARGE', direction: 'MINIMIZE' } },
      default_objective: 'CHARGE',
    });
    expect($('[data-notice="environment"]').textContent).toContain('steering');
    expect($('[data-environment="steering"]')).toBeTruthy();
    $('#opt-env-close').click();
    expect(dialog()).toBeNull();
    const offered = Array.from($('#opt-su-env').querySelectorAll('option'), (o) => o.value);
    expect(offered).toContain('steering');
  });

  test('a channel that does not answer is named after the save, which stands', async () => {
    const { w } = await newForm((w) => (w.values = { CHARGE: 1 }));
    await fill();
    $('#opt-env-save').click();
    await settle();
    expect(changes(w)).toHaveLength(1);
    const note = $('[data-notice="environment"]');
    expect(note.classList).toContain('osprey-banner--warn');
    expect(note.textContent).toContain('H:SP did not answer');
  });

  test('a form that lacks something sends nothing and marks each field', async () => {
    const { w } = await newForm();
    $('#opt-env-save').click();
    await settle();
    expect(changes(w)).toHaveLength(0);
    expect($('[data-field="name"]').classList).toContain('is-err');
    expect($('[data-field="k1:channel"] .opt-field-issue').textContent).toBeTruthy();
    expect($('[data-notice="refused"]').textContent).toContain('Not saved');
  });

  test('a refused range shows at its knob, the rest in the foot, and the entries stay', async () => {
    const { w } = await newForm();
    await fill();
    const sentence = "knob 'H:SP': its range 1.0 to 2.0 goes beyond the limits of H:SP, 0.0 to 1.5";
    w.refusal = { status: 422, detail: sentence };
    $('#opt-env-save').click();
    await settle();
    expect($('[data-row="k1"] > .opt-field-issue').textContent).toBe(sentence);
    expect($('#opt-env-k1-max').value).toBe('2');
    w.refusal = { status: 403, detail: 'only an admin can create an environment' };
    $('#opt-env-save').click();
    await settle();
    expect($('[data-notice="refused"]').textContent).toContain('only an admin');
    expect($('#opt-env-name').value).toBe('steering');
  });

  test('a largest change per write is saved with its knob, and refused at its field', async () => {
    const { w } = await newForm();
    await fill();
    const fold = () =>
      /** @type {HTMLDetailsElement} */ (/** @type {unknown} */ ($('[data-row="k1"] details')));
    expect(fold().open).toBe(false);
    type('#opt-env-k1-max_step', '0.05');
    const msg = "Value error, variable 'H:SP': max_step must be a finite positive number, got 0.05";
    w.refusal = { status: 422, detail: [{ loc: ['body'], msg }] };
    $('#opt-env-save').click();
    await settle();
    expect(changes(w)[0].body.variables['H:SP'].max_step).toBe(0.05);
    expect(fold().open).toBe(true);
    expect($('[data-field="k1:max_step"] .opt-field-issue').textContent).toContain('max_step must');
  });

  test('a second press while a save is under way sends nothing', async () => {
    const { w } = await newForm();
    await fill();
    $('#opt-env-save').click();
    $('#opt-env-save').click();
    await settle();
    expect(changes(w)).toHaveLength(1);
  });

  test('Escape on entries asks before it discards them', async () => {
    await newForm();
    type('#opt-env-name', 'steering');
    const escape = () =>
      $('#opt-env-name').dispatchEvent(
        new KeyboardEvent('keydown', { key: 'Escape', bubbles: true })
      );
    escape();
    expect(text()).toContain('Discard what you entered?');
    $('#opt-env-stay').click();
    expect($('#opt-env-name').value).toBe('steering');
    escape();
    $('#opt-env-discard').click();
    expect(document.querySelector('#opt-env-name')).toBeNull();
  });

  test('a poll leaves the field in use alone', async () => {
    const { panel } = await newForm();
    const input = $('#opt-env-name');
    input.focus();
    await panel.actions.refresh();
    await settle();
    expect($('#opt-env-name')).toBe(input);
    expect(document.activeElement).toBe(input);
  });
});

describe('the list', () => {
  const STORED = {
    name: 'injector',
    variables: { 'H:SP': { min: 0, max: 1, step_size: 0.1 } },
    observables: { CHARGE: { channel: 'CHARGE', direction: 'MAXIMIZE' } },
    default_objective: 'CHARGE',
    settle_seconds: 2,
  };
  const LIST = [
    info('injector'),
    info('filed', { id: 'filed', source: 'file' }),
    info('coded', { id: 'coded', source: 'plugin', revision: null }),
    info('broken', { valid: false, error: 'the name is also used by a file' }),
  ];
  const open = async (/** @type {(w: ReturnType<typeof world>) => void} */ more = () => {}) => {
    const booted = await boot((w) => {
      w.environments = LIST;
      w.content = { 'id-injector': STORED, 'id-second': { ...STORED, name: 'second' } };
      more(w);
    });
    $('#environments-btn').click();
    await settle();
    return booted;
  };
  test('a change sends the whole content over the revision that was read', async () => {
    const { w } = await open();
    $('#opt-env-change-0').click();
    await settle();
    $('#opt-env-target-va').click();
    type('#opt-env-k1-max', '2');
    await settle();
    $('#opt-env-save').click();
    await settle();
    const [sent] = changes(w);
    expect(sent).toMatchObject({ method: 'PUT', path: 'relay/environments/id-injector' });
    expect(sent.query.get('revision')).toBe('r1');
    expect(sent.body).toEqual({
      ...STORED,
      variables: { 'H:SP': { min: 0, max: 2, step_size: 0.1 } },
    });
  });

  test('a copy opens in the form, with what it leaves out', async () => {
    const { w } = await open((w) => (w.leftOut = ['its machine checks']));
    $('#opt-env-copy-2').click();
    type('#opt-env-copy', 'second');
    $('#opt-env-copy-go').click();
    await settle();
    expect(changes(w)[0]).toMatchObject({
      path: 'relay/environments/coded/copy',
      body: { name: 'second' },
    });
    expect($('#opt-env-name').value).toBe('second');
    expect(text()).toContain('its machine checks');
  });

  test('a delete asks first; a refused one keeps the entry and says why', async () => {
    const { w } = await open();
    $('#opt-env-delete-0').click();
    expect(changes(w)).toHaveLength(0);
    w.refusal = { status: 409, detail: 'A job on this environment is running or paused' };
    $('#opt-env-delete').click();
    await settle();
    expect($('[data-environment="injector"]').textContent).toContain('running or paused');
    w.refusal = null;
    $('#opt-env-delete').click();
    await settle();
    expect(changes(w).at(-1)?.query.get('revision')).toBe('r1');
    expect(document.querySelector('[data-environment="injector"]')).toBeNull();
  });

  test('stays on screen while it is read again, and when that read fails', async () => {
    const { w, panel } = await open();
    /** @type {() => void} */
    let release = () => {};
    w.listHeld = new Promise((resolve) => (release = resolve));
    w.listStatus = 503;
    const read = panel.actions.loadCatalog();
    await settle();
    expect(dialog()?.querySelectorAll('[data-environment]')).toHaveLength(4);
    release();
    await read;
    expect(dialog()?.querySelectorAll('[data-environment]')).toHaveLength(4);
    expect($('[data-notice="unread"]').textContent).toContain('service down');
  });
});

describe('the empty screen without an environment', () => {
  const stage = () => $('#stage');

  test('offers an admin a new one, in the stage and as the primary action', async () => {
    await boot();
    expect(stage().textContent).toContain('No environment exists yet');
    expect($('#primary-slot').textContent).toBe('New environment');
    expect($('#inspector .opt-insp-foot').hidden).toBe(true);
    /** @type {HTMLElement} */ (stage().querySelector('button')).click();
    expect($('#opt-env-name')).toBeTruthy();
  });

  test('tells anyone else who can create one, and offers nothing', async () => {
    await boot((w) => (w.session = { owner: 'bo', admin: false, admins: ['ann', 'cy'] }));
    expect(stage().textContent).toContain('ann, cy');
    expect(stage().querySelector('button')).toBeNull();
    expect($('#primary-slot').textContent).toBe('');
  });

  test('says why nobody can, where the deployment has no admin', async () => {
    const reason = 'no login on the roster is an admin';
    await boot((w) => {
      w.session = { owner: 'bo', admin: false, admins: [], no_admin_reason: reason };
    });
    expect(stage().textContent).toContain(reason);
  });

  test('a list that could not be read is not an empty one', async () => {
    await boot((w) => (w.listStatus = 503));
    expect(stage().textContent).not.toContain('No environment');
    expect(stage().textContent).toContain('No draft and no run');
  });
});
