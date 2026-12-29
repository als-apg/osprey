// @ts-check
/**
 * DOM tests for the limit editor's add-channel flow (settings-page/limit-editor.js):
 * adding a channel the Channel limits table does not list, driven through
 * settings-page/limits.js and reached from a Channels search answer in
 * settings-page/search.js:
 *   npx vitest run tests/interfaces/web_terminal/settings-page/limit-editor.test.mjs
 */

import { test, expect, describe, beforeEach, vi } from 'vitest';

import { renderLimits } from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/limits.js';
import { searchAnswers } from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/search.js';

/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/limits-model.js').LimitRow} LimitRow */
/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/limits-model.js').LimitsPayload} LimitsPayload */
/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/draft.js').Staging} Staging */

const RF = 'SR:RF:CAVITY:01:FREQUENCY:SP';
const QD = 'SR:MAG:QD:01:CURRENT:SP';
const UNKNOWN = 'SR:NEW:THING:01:SP';
const FLAG = 'unknown channel';

/** @param {string} name @param {any} [current] */
function change(name, current = null) {
  return {
    handle: `limits:${name}`,
    type: 'limits',
    values: [],
    current,
    may_propose: true,
  };
}

/** @param {string} name @returns {LimitRow} */
function tableRow(name) {
  return {
    name,
    min: 500,
    max: 500.8,
    max_step: 0.01,
    writable: true,
    refused: null,
    unit: 'MHz',
    unit_unknown: null,
    description: null,
    change: change(name, { min_value: 500, max_value: 500.8, max_step: 0.01, writable: true }),
  };
}

/** @param {Partial<LimitsPayload>} [over] @returns {LimitsPayload} */
function payload(over = {}) {
  const database = over.has_channel_database ?? true;
  return /** @type {LimitsPayload} */ ({
    label: 'Channel limits',
    mode: 'allowlist',
    mode_line: 'Channels not in the table: written without a range check.',
    on: true,
    off: null,
    empty: null,
    has_channel_database: database,
    words: {
      refused: 'writes refused',
      no_max_step: 'No max step',
      not_listed: database ? 'Not listed' : null,
      unit_unknown: 'unit unknown',
      add_channel: 'Add a channel',
      unknown_channel: FLAG,
    },
    count: 1,
    page_size: 25,
    rows: [tableRow(RF)],
    ...over,
  });
}

/** The not-listed route's answer for `q`: database rows that match, and `q` itself when unknown. */
function notListed(/** @type {string} */ q, database = true) {
  const rows =
    database && q && QD.includes(q)
      ? [
          {
            name: QD,
            unit: 'A',
            unit_unknown: null,
            description: 'Quadrupole current',
            unknown: null,
            change: change(QD),
          },
        ]
      : [];
  const known = q === RF || (database && q === QD);
  const single = Boolean(q) && !/[\s*?]/.test(q);
  return {
    available: database,
    total: rows.length,
    offset: 0,
    next_offset: null,
    rows,
    unknown:
      single && !known
        ? {
            name: q,
            unit: null,
            unit_unknown: 'unit unknown',
            description: null,
            unknown: FLAG,
            change: change(q),
          }
        : null,
  };
}

/** @param {{ can_stage?: boolean }} [over] */
function staging(over = {}) {
  /** @type {Array<[string, any]>} */
  const staged = [];
  return {
    changes: {
      admin: false,
      can_stage: over.can_stage ?? true,
      no_tray:
        over.can_stage === false ? 'Proposed changes are not available on this login.' : null,
      copy: {
        tray: { proposed: 'proposed', add: 'Add to proposed changes' },
        marks: {},
      },
    },
    line: () => null,
    error: () => null,
    stage: (/** @type {string} */ handle, /** @type {any} */ value) =>
      void staged.push([handle, value]),
    staged,
  };
}

/** @type {HTMLElement} */
let body;

beforeEach(() => {
  document.body.innerHTML =
    '<div class="settings-page"><div class="vhead"><span class="t-title">Channel limits</span></div><div class="settings-detail"></div></div>';
  body = /** @type {HTMLElement} */ (document.querySelector('.settings-detail'));
});

/**
 * @param {ReturnType<typeof staging>} stage
 * @param {{ name?: string, database?: boolean, big?: boolean }} [opts]  `big`: a table past one
 *   page, so the chips (Not listed among them) show
 */
async function mount(stage, opts = {}) {
  const database = opts.database ?? true;
  const rows = [tableRow(RF)];
  if (opts.big) {
    for (let i = 1; i <= 30; i++) rows.push(tableRow(`BR:MAG:HCM:${i}:CURRENT:SP`));
  }
  const loadNotListed = vi.fn(async (/** @type {string} */ q) => notListed(q, database));
  await renderLimits(body, opts.name ? { name: opts.name } : {}, {
    load: async () => payload({ has_channel_database: database, rows, count: rows.length }),
    loadNotListed,
    staging: /** @type {Staging} */ (/** @type {unknown} */ (stage)),
  });
  return loadNotListed;
}

function addButton() {
  return /** @type {HTMLButtonElement | null} */ (body.querySelector('.limits-add .add-channel'));
}

function channelInput() {
  return /** @type {HTMLInputElement} */ (body.querySelector('.limits-add input[name="channel"]'));
}

/** @param {HTMLInputElement} input @param {string} value */
function type(input, value) {
  input.value = value;
  input.dispatchEvent(new Event('input'));
}

/** @param {HTMLElement} editor @param {string} name @param {string} value */
function field(editor, name, value) {
  type(/** @type {HTMLInputElement} */ (editor.querySelector(`input[name="${name}"]`)), value);
}

function addEditor() {
  return /** @type {HTMLElement | null} */ (body.querySelector('.limits-add .limit-editor'));
}

describe('Add a channel', () => {
  test('offered under the table to a login with a tray, in the served words', async () => {
    await mount(staging());
    expect(addButton()?.textContent).toBe('Add a channel');
    expect(channelInput()).toBeNull();
  });

  test('not offered to a login with no tray', async () => {
    await mount(staging({ can_stage: false }));
    expect(addButton()).toBeNull();
  });

  test('an unknown name stages as a limit line and shows its served flag in the editor', async () => {
    const stage = staging();
    const lookup = await mount(stage);
    addButton()?.click();
    expect(addButton()).toBeNull();
    type(channelInput(), UNKNOWN);
    await vi.waitFor(() => expect(addEditor()).not.toBeNull());
    expect(lookup).toHaveBeenLastCalledWith(UNKNOWN, 0, expect.anything());
    const editor = /** @type {HTMLElement} */ (addEditor());
    expect(editor.dataset.name).toBe(UNKNOWN);
    expect(editor.querySelector('.flag')?.textContent).toBe(FLAG);
    expect(editor.querySelector('.remove')).toBeNull();
    field(editor, 'min_value', '-5');
    field(editor, 'max_value', '5');
    /** @type {HTMLButtonElement} */ (editor.querySelector('.add-change')).click();
    expect(stage.staged).toEqual([
      [`limits:${UNKNOWN}`, { min_value: -5, max_value: 5, max_step: null, writable: true }],
    ]);
    expect(channelInput()).toBeNull();
    expect(addButton()).not.toBeNull();
  });

  test('a database channel is picked from the matches and opens unflagged', async () => {
    const stage = staging();
    await mount(stage);
    addButton()?.click();
    type(channelInput(), 'MAG:QD');
    await vi.waitFor(() => expect(body.querySelector('.limits-add .pick button')).not.toBeNull());
    // The typed text is a name of its own too: offered beside the matches, flagged.
    expect(addEditor()?.dataset.name).toBe('MAG:QD');
    expect(addEditor()?.querySelector('.flag')?.textContent).toBe(FLAG);
    const pick = /** @type {HTMLButtonElement} */ (body.querySelector('.limits-add .pick button'));
    expect(pick.textContent).toBe(QD);
    pick.click();
    await vi.waitFor(() => expect(addEditor()?.dataset.name).toBe(QD));
    const editor = /** @type {HTMLElement} */ (addEditor());
    expect(editor.querySelector('.flag')).toBeNull();
    expect(channelInput().value).toBe(QD);
    field(editor, 'min_value', '0');
    field(editor, 'max_value', '10');
    /** @type {HTMLButtonElement} */ (editor.querySelector('.add-change')).click();
    expect(stage.staged).toEqual([
      [`limits:${QD}`, { min_value: 0, max_value: 10, max_step: null, writable: true }],
    ]);
  });

  test('a name the table lists opens its own entry', async () => {
    await mount(staging());
    addButton()?.click();
    type(channelInput(), RF);
    await vi.waitFor(() => expect(addEditor()?.dataset.name).toBe(RF));
    const editor = /** @type {HTMLElement} */ (addEditor());
    expect(editor.querySelector('.remove')).not.toBeNull();
    expect(editor.querySelector('.flag')).toBeNull();
  });

  test('Cancel closes the editor back to the action', async () => {
    const stage = staging();
    await mount(stage);
    addButton()?.click();
    type(channelInput(), UNKNOWN);
    await vi.waitFor(() => expect(addEditor()).not.toBeNull());
    const editor = /** @type {HTMLElement} */ (addEditor());
    /** @type {HTMLButtonElement} */ (editor.querySelector('.cancel')).click();
    expect(channelInput()).toBeNull();
    expect(addButton()).not.toBeNull();
    expect(stage.staged).toEqual([]);
  });
});

describe('from a Channels search answer', () => {
  /** The target the search answer for an unknown name opens. */
  function unknownTarget(database = true) {
    const groups = searchAnswers(
      { channels: [], permissions: [], helpers: [], skills: [] },
      UNKNOWN,
      notListed(UNKNOWN, database)
    );
    const answer = groups[0].answers.find((a) => a.name === UNKNOWN);
    expect(answer?.detail).toBe(FLAG);
    return /** @type {{ section: string, name: string }} */ (answer?.target);
  }

  test('with a channel database: Not listed lists the name flagged, and it stages', async () => {
    const target = unknownTarget();
    expect(target.section).toBe('channel-limits');
    const stage = staging();
    await mount(stage, { name: target.name, big: true });
    await vi.waitFor(() =>
      expect(body.querySelector(`tr.limits-row[data-name="${UNKNOWN}"]`)).not.toBeNull()
    );
    const tr = /** @type {HTMLElement} */ (
      body.querySelector(`tr.limits-row[data-name="${UNKNOWN}"]`)
    );
    tr.click();
    const editor = /** @type {HTMLElement} */ (body.querySelector('.limits-table .limit-editor'));
    expect(editor.dataset.name).toBe(UNKNOWN);
    expect(editor.querySelector('.flag')?.textContent).toBe(FLAG);
    field(editor, 'min_value', '1');
    field(editor, 'max_value', '2');
    /** @type {HTMLButtonElement} */ (editor.querySelector('.add-change')).click();
    expect(stage.staged).toEqual([
      [`limits:${UNKNOWN}`, { min_value: 1, max_value: 2, max_step: null, writable: true }],
    ]);
  });

  test('without a channel database: the name opens in Add a channel, flagged, and it stages', async () => {
    const target = unknownTarget(false);
    expect(target.section).toBe('channel-limits');
    const stage = staging();
    await mount(stage, { name: target.name, database: false });
    await vi.waitFor(() => expect(addEditor()?.dataset.name).toBe(UNKNOWN));
    expect(channelInput().value).toBe(UNKNOWN);
    const editor = /** @type {HTMLElement} */ (addEditor());
    expect(editor.querySelector('.flag')?.textContent).toBe(FLAG);
    field(editor, 'min_value', '1');
    field(editor, 'max_value', '2');
    /** @type {HTMLButtonElement} */ (editor.querySelector('.add-change')).click();
    expect(stage.staged).toEqual([
      [`limits:${UNKNOWN}`, { min_value: 1, max_value: 2, max_step: null, writable: true }],
    ]);
  });
});
