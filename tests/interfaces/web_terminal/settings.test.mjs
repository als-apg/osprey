// @ts-check
/**
 * Unit tests for the Web Terminal Agent Settings panel's write path
 * (settings.js's `applySettings`, reached via `initSettings()`'s
 * confirm-button wiring):
 *   npx vitest run tests/interfaces/web_terminal/settings.test.mjs
 *
 * Covers the raw-mode PUT and form-mode PATCH `/api/config` calls being
 * prefix-aware via `window.__OSPREY_PREFIX__` (multi-user deployments) --
 * `fetchJSON` (api.js) already prefixes GET, but these are raw `fetch()`
 * calls with request options `fetchJSON` doesn't support, so settings.js
 * applies the shared `withPrefix` helper (imported from api.js) to these
 * paths directly.
 *
 * Only the confirm-button's direct click is driven here (not the
 * apply-button -> confirm-dialog gate) since `applySettings` is not
 * exported and the confirm button is wired straight to it -- clicking it
 * exercises the same function without needing to also drive the dialog's
 * visibility. The stubbed fetch responds not-ok, so `applySettings` throws
 * before reaching the post-save `restartTerminal()`/`startTerminal()` tail
 * (a real WebSocket/xterm.js round trip out of scope for this fetch-prefix
 * guard -- see terminal-resume.test.mjs for that surface).
 */

import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

import {
  initSettings,
  openDrawerTab,
} from '../../../src/osprey/interfaces/web_terminal/static/js/settings.js';

// The control types GET /api/config serves alongside the sections.
const SERVED_FIELDS = JSON.parse(
  readFileSync(
    resolve(
      dirname(fileURLToPath(import.meta.url)),
      '../../fixtures/settings_registry/served_fields.json'
    ),
    'utf8'
  )
);

/** Mount the minimal DOM `initSettings()` and `applySettings()` need. */
function mountFixture() {
  document.body.innerHTML = `
    <div id="settings-drawer"></div>
    <div id="tab-config">
      <button class="settings-mode-btn" data-mode="raw"></button>
      <button class="settings-mode-btn" data-mode="form"></button>
      <button class="settings-apply-btn"></button>
      <div class="settings-confirm-overlay">
        <label class="settings-confirm-skip"><input type="checkbox" class="settings-confirm-skip-box"></label>
        <button class="settings-confirm-btn"></button>
        <button class="settings-cancel-btn"></button>
      </div>
      <div class="settings-status"></div>
    </div>
    <div id="settings-form"></div>
    <textarea id="settings-raw-editor">model: anthropic/claude-sonnet</textarea>
  `;
}

/** A not-ok JSON response, so `applySettings` throws before its restart tail. */
function notOkResponse() {
  return {
    ok: false,
    status: 500,
    json: () => Promise.resolve({ detail: 'boom' }),
  };
}

/**
 * Mount the panel and put it in form mode through its own switch. The mode
 * lives at module scope and outlives a remount, so every case starts from the
 * mode the DOM's default button names.
 */
function setUpPanel() {
  mountFixture();
  initSettings();
  /** @type {HTMLElement} */ (
    document.querySelector('.settings-mode-btn[data-mode="form"]')
  ).click();
}

beforeEach(() => {
  setUpPanel();
});

afterEach(() => {
  vi.unstubAllGlobals();
  delete window.__OSPREY_PREFIX__;
});

describe('applySettings: raw mode PUT', () => {
  test.each([
    ['/u/alice', '/u/alice/api/config'],
    [undefined, '/api/config'],
  ])('PUTs the raw config through the multi-user prefix (prefix %s)', async (prefix, expected) => {
    if (prefix !== undefined) window.__OSPREY_PREFIX__ = prefix;
    const fetchMock = vi.fn(() => Promise.resolve(notOkResponse()));
    vi.stubGlobal('fetch', fetchMock);

    /** @type {HTMLElement} */ (
      document.querySelector('.settings-mode-btn[data-mode="raw"]')
    ).click();
    /** @type {HTMLElement} */ (document.querySelector('.settings-confirm-btn')).click();
    await new Promise((resolve) => setTimeout(resolve, 0));

    expect(fetchMock).toHaveBeenCalledWith(
      expected,
      expect.objectContaining({
        method: 'PUT',
      })
    );
  });
});

/**
 * A raw-mode case must not leak raw mode into the next one: setup leaves the
 * panel in form mode, where Apply with no changes sends nothing.
 */
describe('panel setup: a known mode per case', () => {
  test('a raw-mode case leaves the next setup in form mode', async () => {
    const fetchMock = vi.fn(() => Promise.resolve(notOkResponse()));
    vi.stubGlobal('fetch', fetchMock);
    /** @type {HTMLElement} */ (
      document.querySelector('.settings-mode-btn[data-mode="raw"]')
    ).click();

    setUpPanel();
    /** @type {HTMLElement} */ (document.querySelector('.settings-confirm-btn')).click();
    await new Promise((resolve) => setTimeout(resolve, 0));

    expect(fetchMock).not.toHaveBeenCalled();
    expect(document.querySelector('.settings-status')?.textContent).toBe('No changes to apply');
  });
});

/**
 * The apply-button gate: dialog by default, waived by "don't ask again",
 * re-shown (pre-ticked) by Shift. The waiver is recorded only when the
 * operator confirms, under the user-scoped key (bare here: single-user).
 */
describe('Apply Settings: the confirm and its waiver', () => {
  const SKIP_KEY = 'osprey-settings-apply-skip-confirm';
  const overlay = () =>
    /** @type {HTMLElement} */ (document.querySelector('.settings-confirm-overlay'));
  const applyBtn = () => /** @type {HTMLElement} */ (document.querySelector('.settings-apply-btn'));
  const skipBox = () =>
    /** @type {HTMLInputElement} */ (document.querySelector('.settings-confirm-skip-box'));

  beforeEach(() => {
    localStorage.clear();
  });

  afterEach(() => {
    localStorage.clear();
  });

  test('with no waiver, Apply shows the dialog and fetches nothing', () => {
    const fetchMock = vi.fn(() => Promise.resolve(notOkResponse()));
    vi.stubGlobal('fetch', fetchMock);

    applyBtn().click();

    expect(overlay().classList.contains('visible')).toBe(true);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  test('confirming with the box ticked records the waiver; the next Apply skips the dialog', async () => {
    const fetchMock = vi.fn(() => Promise.resolve(notOkResponse()));
    vi.stubGlobal('fetch', fetchMock);
    /** @type {HTMLElement} */ (
      document.querySelector('.settings-mode-btn[data-mode="raw"]')
    ).click();

    applyBtn().click();
    skipBox().click();
    /** @type {HTMLElement} */ (document.querySelector('.settings-confirm-btn')).click();
    await new Promise((resolve) => setTimeout(resolve, 0));

    expect(localStorage.getItem(SKIP_KEY)).toBe('1');
    expect(fetchMock).toHaveBeenCalledTimes(1);

    applyBtn().click();
    await new Promise((resolve) => setTimeout(resolve, 0));

    expect(overlay().classList.contains('visible')).toBe(false);
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  test('Shift on Apply re-shows a waived dialog, pre-ticked, and unticking there undoes the waiver', async () => {
    localStorage.setItem(SKIP_KEY, '1');
    const fetchMock = vi.fn(() => Promise.resolve(notOkResponse()));
    vi.stubGlobal('fetch', fetchMock);

    applyBtn().dispatchEvent(new MouseEvent('click', { shiftKey: true, bubbles: true }));

    expect(overlay().classList.contains('visible')).toBe(true);
    expect(skipBox().checked).toBe(true);
    expect(fetchMock).not.toHaveBeenCalled();

    skipBox().click();
    /** @type {HTMLElement} */ (document.querySelector('.settings-confirm-btn')).click();
    await new Promise((resolve) => setTimeout(resolve, 0));

    expect(localStorage.getItem(SKIP_KEY)).toBeNull();
  });
});

/**
 * The command-palette gate seam. `openDrawerTab` is the SINGLE gated entry the
 * palette (and `revealSetting`) build on: it must clear the warning gate first,
 * then activate a tab, and report whether the tab actually became active.
 */
describe('openDrawerTab: gated tab activation', () => {
  const ACK_KEY = 'osprey-settings-warning-ack';

  /** @type {any} */ let drawer;
  /** @type {HTMLElement} */ let tab;

  /** Stub `/health` (reached via fetchJSON) to hand back a server session id.
   * @param {string} sessionId */
  function stubHealth(sessionId) {
    vi.stubGlobal(
      'fetch',
      vi.fn((url) =>
        String(url).endsWith('/health')
          ? Promise.resolve({
              ok: true,
              status: 200,
              statusText: 'OK',
              json: () => Promise.resolve({ session_id: sessionId }),
            })
          : Promise.resolve(notOkResponse())
      )
    );
  }

  beforeEach(() => {
    localStorage.clear();
    document.body.innerHTML = `
      <button data-drawer-trigger="settings-drawer"></button>
      <div id="settings-drawer">
        <div class="drawer-tab" data-tab="tab-config"></div>
      </div>
      <div id="tab-config"></div>
    `;
    drawer = document.getElementById('settings-drawer');
    // The real osprey-drawer supplies open()/close(); the fixture stubs them.
    drawer.open = vi.fn(() => drawer.setAttribute('open', ''));
    drawer.close = vi.fn(() => drawer.removeAttribute('open'));
    tab = /** @type {HTMLElement} */ (document.querySelector('.drawer-tab'));
    initSettings();
  });

  afterEach(() => {
    localStorage.clear();
  });

  test('returns false without polling when the target tab never gains .active (unsaved-changes veto)', async () => {
    localStorage.setItem(ACK_KEY, 'srv-1');
    stubHealth('srv-1');

    const result = await openDrawerTab('tab-config');

    // Fixture tab has no component handler, so the click adds no `.active`.
    expect(tab.classList.contains('active')).toBe(false);
    expect(result).toBe(false);
  });
});

describe('form mode: enum fields', () => {
  /** @param {Record<string, any>} sections */
  function stubConfig(sections) {
    vi.stubGlobal(
      'fetch',
      vi.fn(() =>
        Promise.resolve({
          ok: true,
          status: 200,
          json: () => Promise.resolve({ sections, raw: '', fields: SERVED_FIELDS }),
        })
      )
    );
  }

  // Served field types are keyed by the full dotted path of a LEAF field, so a
  // key naming a nested block never matches anything and its enum silently falls
  // through to a free-text input. Pin the rendered control to a <select>.
  test('a served enum leaf renders as a select over its declared options', async () => {
    stubConfig({
      claude_code: { effort: 'medium', default_model: 'sonnet' },
    });

    /** @type {HTMLElement} */ (document.getElementById('tab-config')).dispatchEvent(
      new Event('drawer:tab-activate')
    );

    const selector = 'select[data-key="claude_code.effort"]';
    await vi.waitFor(() => expect(document.querySelector(selector)).not.toBeNull());
    const select = /** @type {HTMLSelectElement} */ (document.querySelector(selector));

    expect([...select.options].map((o) => o.value)).toEqual(['low', 'medium', 'high', 'max']);
    expect(select.value).toBe('medium');
    // The sibling string leaf is not an enum, and the block itself is not a field.
    expect(document.querySelector('[data-key="claude_code.default_model"]')?.tagName).toBe('INPUT');
  });

  // Per-tool approval policies are a served map type, not a hand-list: the approval
  // hook resolves a policy for any tool it gates, so a deployment that states a
  // tool the drawer was never told about still gets the policy select rather
  // than a free-text box that can spell a policy the hook does not know.
  test('any approval.tools.* leaf renders as a policy select', async () => {
    stubConfig({
      approval: {
        default_policy: 'always',
        tools: { channel_write: 'always', queue_start: 'selective' },
      },
    });

    /** @type {HTMLElement} */ (document.getElementById('tab-config')).dispatchEvent(
      new Event('drawer:tab-activate')
    );

    const selector = 'select[data-key="approval.tools.queue_start"]';
    await vi.waitFor(() => expect(document.querySelector(selector)).not.toBeNull());
    const select = /** @type {HTMLSelectElement} */ (document.querySelector(selector));

    expect([...select.options].map((o) => o.value)).toEqual(['always', 'selective', 'skip']);
    expect(select.value).toBe('selective');
    expect(
      /** @type {HTMLSelectElement} */ (
        document.querySelector('select[data-key="approval.tools.channel_write"]')
      ).value
    ).toBe('always');
  });
});

describe('form mode: protected keys', () => {
  const NOTE = "Set in the profile's config: block — re-run osprey build to change.";

  /**
   * @param {Record<string, any>} sections
   * @param {string[]} [protectedKeys]
   */
  function configResponse(sections, protectedKeys) {
    const payload =
      protectedKeys === undefined
        ? { sections, raw: '', fields: SERVED_FIELDS }
        : { sections, raw: '', fields: SERVED_FIELDS, protected: protectedKeys };
    return { ok: true, status: 200, json: () => Promise.resolve(payload) };
  }

  /**
   * @param {Record<string, any>} sections
   * @param {string[]} [protectedKeys]
   */
  function stubConfig(sections, protectedKeys) {
    vi.stubGlobal(
      'fetch',
      vi.fn(() => Promise.resolve(configResponse(sections, protectedKeys)))
    );
  }

  /** @param {string} key */
  async function openFormAt(key) {
    /** @type {HTMLElement} */ (document.getElementById('tab-config')).dispatchEvent(
      new Event('drawer:tab-activate')
    );
    const selector = `[data-key="${key}"]`;
    await vi.waitFor(() => expect(document.querySelector(selector)).not.toBeNull());
  }

  /** @param {string} key */
  const control = (key) =>
    /** @type {HTMLInputElement} */ (document.querySelector(`[data-key="${key}"]`));
  /** @param {string} key */
  const row = (key) => /** @type {HTMLElement} */ (control(key).closest('.settings-field'));
  /** @param {string} key */
  const section = (key) => /** @type {HTMLElement} */ (control(key).closest('.settings-section'));
  /** @param {Element} el */
  const notesIn = (el) => [...el.querySelectorAll('.settings-field-note')];
  /** @param {Element} el */
  const ownNotes = (el) =>
    [...el.children].filter((c) => c.classList.contains('settings-field-note'));

  test('a fully protected section carries one note and greys its controls', async () => {
    stubConfig({ approval: { enabled: true }, claude_code: { default_model: 'sonnet' } }, [
      'approval.enabled',
    ]);
    await openFormAt('approval.enabled');

    expect(control('approval.enabled').disabled).toBe(true);
    expect(control('approval.enabled').checked).toBe(true);
    expect(row('approval.enabled').classList.contains('settings-field-protected')).toBe(true);
    expect(notesIn(section('approval.enabled'))).toHaveLength(1);
    expect(ownNotes(section('approval.enabled')).map((n) => n.textContent)).toEqual([NOTE]);
    expect(notesIn(row('approval.enabled'))).toHaveLength(0);

    expect(control('claude_code.default_model').disabled).toBe(false);
    expect(notesIn(section('claude_code.default_model'))).toHaveLength(0);
  });

  test('a protected leaf inside an editable section carries its own note', async () => {
    stubConfig({ claude_code: { default_model: 'sonnet', permissions: { deny: [] } } }, [
      'claude_code.permissions.deny',
    ]);
    await openFormAt('claude_code.permissions.deny');

    expect(ownNotes(section('claude_code.permissions.deny'))).toHaveLength(0);
    expect(notesIn(row('claude_code.permissions.deny')).map((n) => n.textContent)).toEqual([NOTE]);
    expect(control('claude_code.permissions.deny').disabled).toBe(true);
    expect(row('claude_code.permissions.deny').classList.contains('settings-field-protected')).toBe(
      true
    );
    expect(control('claude_code.default_model').disabled).toBe(false);
    expect(notesIn(row('claude_code.default_model'))).toHaveLength(0);
  });

  test('Apply never sends a protected key', async () => {
    const sections = { control_system: { type: null }, claude_code: { default_model: 'sonnet' } };
    const fetchMock = vi.fn((/** @type {string} */ _url, /** @type {any} */ opts) =>
      Promise.resolve(
        !opts || !opts.method || opts.method === 'GET'
          ? configResponse(sections, ['control_system.type'])
          : notOkResponse()
      )
    );
    vi.stubGlobal('fetch', fetchMock);
    await openFormAt('claude_code.default_model');

    const model = control('claude_code.default_model');
    model.value = 'opus';
    model.dispatchEvent(new Event('input'));
    /** @type {HTMLElement} */ (document.querySelector('.settings-confirm-btn')).click();

    await vi.waitFor(() =>
      expect(
        fetchMock.mock.calls.filter(([, opts]) => opts && opts.method === 'PATCH')
      ).toHaveLength(1)
    );
    const [, patch] = /** @type {[string, any]} */ (
      fetchMock.mock.calls.find(([, opts]) => opts && opts.method === 'PATCH')
    );
    expect(Object.keys(JSON.parse(patch.body).updates)).toEqual(['claude_code.default_model']);
  });

  test('a payload without protected renders every control enabled', async () => {
    stubConfig({ approval: { enabled: true }, claude_code: { default_model: 'sonnet' } });
    await openFormAt('approval.enabled');

    const controls = /** @type {NodeListOf<HTMLInputElement>} */ (
      document.querySelectorAll('#settings-form [data-key]')
    );
    expect(controls.length).toBe(2);
    for (const c of controls) expect(c.disabled).toBe(false);
    expect(document.querySelectorAll('.settings-field-note')).toHaveLength(0);
    expect(document.querySelectorAll('.settings-field-protected')).toHaveLength(0);
  });
});

/**
 * Apply sends what the operator changed and nothing else. A value the form
 * cannot show as an editable field (an object inside a list, a list of lists)
 * is shown read-only and never written back, and an untouched field whose value
 * is null is not turned into '' / false / the first option of a select.
 */
describe('form mode: Apply writes only what the operator changed', () => {
  /** @param {Record<string, any>} sections */
  function stubForPatch(sections) {
    const fetchMock = vi.fn((/** @type {string} */ _url, /** @type {any} */ opts) =>
      Promise.resolve(
        !opts || !opts.method || opts.method === 'GET'
          ? {
              ok: true,
              status: 200,
              json: () => Promise.resolve({ sections, raw: '', fields: SERVED_FIELDS }),
            }
          : notOkResponse()
      )
    );
    vi.stubGlobal('fetch', fetchMock);
    return fetchMock;
  }

  /** @param {string} key */
  async function openFormAt(key) {
    /** @type {HTMLElement} */ (document.getElementById('tab-config')).dispatchEvent(
      new Event('drawer:tab-activate')
    );
    await vi.waitFor(() => expect(document.querySelector(`[data-key="${key}"]`)).not.toBeNull());
  }

  /** @param {string} key */
  const control = (key) =>
    /** @type {HTMLInputElement} */ (document.querySelector(`[data-key="${key}"]`));

  /** @param {string} key @param {string} value */
  function type(key, value) {
    const input = control(key);
    input.value = value;
    input.dispatchEvent(new Event('input'));
  }

  /**
   * Click Apply's confirm and return the PATCH's updates, or null when the
   * form had nothing to send.
   * @param {ReturnType<typeof vi.fn>} fetchMock
   */
  async function applyAndReadUpdates(fetchMock) {
    /** @type {HTMLElement} */ (document.querySelector('.settings-confirm-btn')).click();
    await new Promise((resolve) => setTimeout(resolve, 0));
    await new Promise((resolve) => setTimeout(resolve, 0));
    const patch = fetchMock.mock.calls.find(
      (/** @type {any[]} */ [, opts]) => opts && opts.method === 'PATCH'
    );
    return patch ? JSON.parse(/** @type {any} */ (patch[1]).body).updates : null;
  }

  const MODELS = [
    { name: 'nomic-embed-text', dimension: 768 },
    { name: 'mxbai-embed-large', dimension: 1024 },
  ];

  test('a list of objects is shown read-only and in a readable form', async () => {
    stubForPatch({ ariel: { text_embedding: { models: MODELS }, enabled: true } });
    await openFormAt('ariel.text_embedding.models');

    const shown = control('ariel.text_embedding.models');
    expect(shown.tagName).not.toBe('INPUT');
    expect(shown.textContent).not.toContain('[object Object]');
    expect(shown.textContent).toContain('nomic-embed-text');
    expect(shown.textContent).toContain('1024');
  });

  test('a list of objects is never written back by Apply', async () => {
    const fetchMock = stubForPatch({
      ariel: { text_embedding: { models: MODELS, provider: 'ollama' } },
    });
    await openFormAt('ariel.text_embedding.provider');

    type('ariel.text_embedding.provider', 'openai');
    const updates = await applyAndReadUpdates(fetchMock);

    expect(updates).toEqual({ 'ariel.text_embedding.provider': 'openai' });
  });

  test('a list of lists is shown read-only too', async () => {
    stubForPatch({
      facility: {
        ranges: [
          [0, 1],
          [2, 3],
        ],
      },
    });
    await openFormAt('facility.ranges');

    expect(control('facility.ranges').tagName).not.toBe('INPUT');
    expect(control('facility.ranges').textContent).toContain('2');
  });

  test('untouched null fields are not sent', async () => {
    const fetchMock = stubForPatch({
      approval: { enabled: null, default_policy: null },
      claude_code: { default_model: null, effort: null, note: 'keep' },
    });
    await openFormAt('claude_code.note');

    type('claude_code.note', 'changed');
    const updates = await applyAndReadUpdates(fetchMock);

    expect(updates).toEqual({ 'claude_code.note': 'changed' });
  });

  test('a simple list still edits and sends as a list', async () => {
    const fetchMock = stubForPatch({ facility: { hosts: ['a', 'b'], ports: [5064, 5065] } });
    await openFormAt('facility.hosts');

    expect(control('facility.hosts').value).toBe('a, b');
    type('facility.hosts', 'a, b, c');
    type('facility.ports', '5064, 5066');
    const updates = await applyAndReadUpdates(fetchMock);

    expect(updates).toEqual({ 'facility.hosts': ['a', 'b', 'c'], 'facility.ports': [5064, 5066] });
  });

  test('a scalar edited back to its original value is not sent', async () => {
    const fetchMock = stubForPatch({ claude_code: { default_model: 'sonnet', note: 'x' } });
    await openFormAt('claude_code.default_model');

    type('claude_code.default_model', 'opus');
    type('claude_code.default_model', 'sonnet');
    type('claude_code.note', 'y');
    const updates = await applyAndReadUpdates(fetchMock);

    expect(updates).toEqual({ 'claude_code.note': 'y' });
  });

  test('a null field the operator fills in is sent', async () => {
    const fetchMock = stubForPatch({ claude_code: { default_model: null, effort: null } });
    await openFormAt('claude_code.default_model');

    type('claude_code.default_model', 'opus');
    const effort = /** @type {HTMLSelectElement} */ (
      /** @type {unknown} */ (control('claude_code.effort'))
    );
    effort.value = 'high';
    effort.dispatchEvent(new Event('change'));
    const updates = await applyAndReadUpdates(fetchMock);

    expect(updates).toEqual({ 'claude_code.default_model': 'opus', 'claude_code.effort': 'high' });
  });
});
