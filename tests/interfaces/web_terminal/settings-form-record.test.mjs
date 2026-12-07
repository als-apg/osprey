// @ts-check
/**
 * The pinned Config form answers (tests/fixtures/settings_registry/form_answers.json)
 * held against what settings.js renders:
 *   npx vitest run tests/interfaces/web_terminal/settings-form-record.test.mjs
 *
 * The form is fed the served control types
 * (tests/fixtures/settings_registry/served_fields.json). Every entry of the
 * record is checked: each enum key renders a select over its values, each bool
 * key renders a toggle even when its value is unset, every child of a map takes
 * the map's item control (including a tool the manifest does not name), and
 * every key on the negative list renders by its value's type alone — never a
 * select or toggle.
 */

import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

import { initSettings } from '../../../src/osprey/interfaces/web_terminal/static/js/settings.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const RECORD = JSON.parse(
  readFileSync(resolve(HERE, '../../fixtures/settings_registry/form_answers.json'), 'utf8')
);
const SERVED_FIELDS = JSON.parse(
  readFileSync(resolve(HERE, '../../fixtures/settings_registry/served_fields.json'), 'utf8')
);
const MANIFEST_TEXT = readFileSync(
  resolve(HERE, '../../../src/osprey/profiles/config_key_manifest.yml'),
  'utf8'
);

/** @typedef {{type: string, values?: string[], item?: {type: string, values?: string[]}}} Field */

/** @type {Record<string, Field>} */
const FIELDS = RECORD.fields;
/** @type {Record<string, Field>} */
const DROPPED_DEAD = RECORD.dropped_dead;
/** @type {string[]} */
const NEGATIVE = RECORD.renders_by_value_type;
/** @type {string} */
const ABSENT_TOOL = RECORD.approval_tools_absent_from_manifest_probe;

/** @param {Record<string, Field>} table @param {string} type */
const keysOfType = (table, type) =>
  Object.entries(table)
    .filter(([, field]) => field.type === type)
    .map(([key]) => key);

function mountFixture() {
  document.body.innerHTML = `
    <div id="settings-drawer"></div>
    <div id="tab-config">
      <button class="settings-mode-btn" data-mode="raw"></button>
      <button class="settings-mode-btn" data-mode="form"></button>
    </div>
    <div id="settings-form"></div>
    <textarea id="settings-raw-editor"></textarea>
  `;
}

/**
 * Nest dotted keys into the sections object `/api/config` serves, each key set
 * to `value` unless another key sits below it (then it is a block).
 *
 * @param {Record<string, any>} entries  dotted key -> value
 */
function nest(entries) {
  /** @type {Record<string, any>} */
  const root = {};
  const keys = Object.keys(entries).sort();
  for (const key of keys) {
    const parts = key.split('.');
    let node = root;
    for (const part of parts.slice(0, -1)) {
      if (node[part] === null || typeof node[part] !== 'object') node[part] = {};
      node = node[part];
    }
    const leaf = parts[parts.length - 1];
    if (!(leaf in node)) node[leaf] = entries[key];
  }
  return root;
}

/**
 * Render `sections` through the real load path and return the controls by key.
 *
 * @param {Record<string, any>} sections
 * @returns {Promise<Map<string, HTMLElement>>}
 */
async function render(sections) {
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
  /** @type {HTMLElement} */ (document.getElementById('tab-config')).dispatchEvent(
    new Event('drawer:tab-activate')
  );
  await vi.waitFor(() =>
    expect(document.querySelectorAll('#settings-form .settings-section').length).toBeGreaterThan(0)
  );
  /** @type {Map<string, HTMLElement>} */
  const byKey = new Map();
  for (const el of /** @type {NodeListOf<HTMLElement>} */ (
    document.querySelectorAll('#settings-form [data-key]')
  )) {
    byKey.set(/** @type {string} */ (el.dataset.key), el);
  }
  return byKey;
}

/** @param {HTMLElement|undefined} el */
const optionValues = (el) => [.../** @type {HTMLSelectElement} */ (el).options].map((o) => o.value);

/** @param {HTMLElement|undefined} el */
const selectedValues = (el) =>
  [.../** @type {HTMLSelectElement} */ (el).options].filter((o) => o.selected).map((o) => o.value);

/** @param {HTMLElement|undefined} el */
function expectToggle(el) {
  expect(el?.tagName).toBe('INPUT');
  const box = /** @type {HTMLInputElement} */ (el);
  expect(box.type).toBe('checkbox');
  expect(box.checked).toBe(false);
  expect(box.parentElement?.classList.contains('toggle-switch')).toBe(true);
}

beforeEach(() => {
  mountFixture();
  initSettings();
  /** @type {HTMLElement} */ (
    document.querySelector('.settings-mode-btn[data-mode="form"]')
  ).click();
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('the record itself', () => {
  test('answers the served sections only, with no key both answered and negative', () => {
    const served = new Set(RECORD.served_sections);
    for (const key of [...Object.keys(FIELDS), ...Object.keys(DROPPED_DEAD), ...NEGATIVE]) {
      expect(served.has(key.split('.')[0]), key).toBe(true);
    }
    for (const key of NEGATIVE) {
      expect(key in FIELDS, key).toBe(false);
      expect(key in DROPPED_DEAD, key).toBe(false);
    }
    for (const field of Object.values(FIELDS)) {
      if (field.type === 'enum') expect(field.values?.length).toBeGreaterThan(0);
    }
  });

  test('the probe tool and the dropped-dead keys are absent from the manifest', () => {
    expect(MANIFEST_TEXT).not.toContain(ABSENT_TOOL);
    for (const key of Object.keys(DROPPED_DEAD)) {
      expect(NEGATIVE).not.toContain(key);
      expect(key in FIELDS).toBe(false);
    }
  });
});

describe('enum keys render a select over their values', () => {
  const enums = keysOfType(FIELDS, 'enum');

  test.each(enums)('%s set to one of its values', async (key) => {
    const values = /** @type {string[]} */ (FIELDS[key].values);
    const byKey = await render(nest({ [key]: values[1] }));
    const select = byKey.get(key);
    expect(select?.tagName).toBe('SELECT');
    expect(optionValues(select)).toEqual(values);
    expect(selectedValues(select)).toEqual([values[1]]);
  });

  test.each(enums)('%s unset offers a blank choice first', async (key) => {
    const byKey = await render(nest({ [key]: null }));
    const select = byKey.get(key);
    expect(select?.tagName).toBe('SELECT');
    expect(optionValues(select)).toEqual(['', ...(FIELDS[key].values ?? [])]);
    expect(/** @type {HTMLSelectElement} */ (select).value).toBe('');
  });
});

describe('bool keys render a toggle even when unset', () => {
  test.each(keysOfType(FIELDS, 'bool'))('%s: null', async (key) => {
    expectToggle((await render(nest({ [key]: null }))).get(key));
  });
});

describe('every child of a map takes the map item', () => {
  const maps = keysOfType(FIELDS, 'map');

  test.each(maps)('%s.<tool absent from the manifest>, unset and set', async (key) => {
    const item = /** @type {Field} */ (FIELDS[key].item);
    expect(item.type).toBe('enum');
    const values = /** @type {string[]} */ (item.values);
    const byKey = await render(
      nest({ [`${key}.${ABSENT_TOOL}`]: null, [`${key}.another_unlisted_tool`]: values[1] })
    );

    const unset = byKey.get(`${key}.${ABSENT_TOOL}`);
    expect(unset?.tagName).toBe('SELECT');
    expect(optionValues(unset)).toEqual(['', ...values]);

    const set = byKey.get(`${key}.another_unlisted_tool`);
    expect(optionValues(set)).toEqual(values);
    expect(/** @type {HTMLSelectElement} */ (set).value).toBe(values[1]);

    // The map itself renders by value type: a block, not a control.
    expect(byKey.has(key)).toBe(false);
  });
});

describe('the negative list renders by value type alone', () => {
  // A key is a block when any recorded key sits below it; a block renders as a
  // group with no control of its own. The answered keys ride along unset so the
  // blocks they share with negative keys keep their shape.
  const recorded = [...NEGATIVE, ...Object.keys(FIELDS)];
  const isBlock = (/** @type {string} */ key) =>
    recorded.some((other) => other.startsWith(`${key}.`));
  const leaves = NEGATIVE.filter((key) => !isBlock(key));

  /** @param {any} value */
  const everyKeySetTo = (value) =>
    nest({
      ...Object.fromEntries(Object.keys(FIELDS).map((key) => [key, null])),
      ...Object.fromEntries(NEGATIVE.map((key) => [key, value])),
    });

  test('unset, no negative key renders as a select or a toggle', async () => {
    const byKey = await render(everyKeySetTo(null));
    for (const key of NEGATIVE) {
      const el = byKey.get(key);
      if (isBlock(key)) {
        expect(el, key).toBeUndefined();
        continue;
      }
      // A null value says nothing about its type: a plain text input.
      expect(el?.tagName, key).toBe('INPUT');
      expect(/** @type {HTMLInputElement} */ (el).type, key).toBe('text');
    }
  });

  test('a negative leaf follows its value: a word is text, a boolean a toggle', async () => {
    const asWord = await render(everyKeySetTo('never'));
    for (const key of leaves) {
      expect(asWord.get(key)?.tagName, key).toBe('INPUT');
      expect(/** @type {HTMLInputElement} */ (asWord.get(key)).type, key).toBe('text');
    }
    const asBool = await render(everyKeySetTo(true));
    for (const key of leaves) {
      expect(/** @type {HTMLInputElement} */ (asBool.get(key)).type, key).toBe('checkbox');
    }
  });
});
