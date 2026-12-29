// @ts-check
/**
 * DOM tests for the Channel limits detail (settings-page/limits.js):
 *   npx vitest run tests/interfaces/web_terminal/settings-page/limits.test.mjs
 */

import { test, expect, describe, beforeEach, vi } from 'vitest';

import { renderLimits } from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/limits.js';

/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/limits-model.js').LimitRow} LimitRow */
/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/limits-model.js').LimitsPayload} LimitsPayload */
/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/limits-model.js').NotListedPage} NotListedPage */

/**
 * @param {string} name
 * @param {Partial<LimitRow>} [over]
 * @returns {LimitRow}
 */
function row(name, over = {}) {
  return {
    name,
    min: -12,
    max: 12,
    max_step: null,
    writable: true,
    refused: null,
    unit: 'A',
    unit_unknown: null,
    description: null,
    ...over,
  };
}

function demoRows() {
  /** @type {LimitRow[]} */
  const rows = [];
  for (const prefix of ['SR', 'BTS', 'BR']) {
    for (let i = 1; i <= 12; i++) {
      rows.push(row(`${prefix}:MAG:HCM:${String(i).padStart(2, '0')}:CURRENT:SP`));
    }
  }
  rows.push(
    row('SR:RF:CAVITY:01:FREQUENCY:SP', {
      min: 500,
      max: 500.8,
      max_step: 0.01,
      unit: 'MHz',
      description: 'RF cavity frequency setpoint',
    })
  );
  rows.push(
    row('SR:VAC:ION-PUMP:01:VOLTAGE:SP', {
      writable: false,
      refused: 'writes refused',
      min: null,
      max: null,
      unit: null,
      unit_unknown: 'unit unknown',
    })
  );
  return rows;
}

/**
 * @param {LimitRow[]} rows
 * @param {Partial<LimitsPayload>} [over]
 * @returns {LimitsPayload}
 */
function payload(rows, over = {}) {
  return {
    label: 'Channel limits',
    mode: 'allowlist',
    mode_line: 'Channels not in the table: written without a range check.',
    on: true,
    off: null,
    empty: null,
    has_channel_database: true,
    words: {
      refused: 'writes refused',
      no_max_step: 'No max step',
      not_listed: 'Not listed',
      unit_unknown: 'unit unknown',
    },
    count: rows.length,
    page_size: 25,
    rows,
    ...over,
  };
}

/** @type {HTMLElement} */
let body;

beforeEach(() => {
  document.body.innerHTML =
    '<div class="settings-page"><div class="vhead"><span class="t-title">Channel limits</span></div><div class="settings-detail"></div></div>';
  body = /** @type {HTMLElement} */ (document.querySelector('.settings-detail'));
});

/** @param {string} selector */
function texts(selector) {
  return [...document.querySelectorAll(selector)].map((n) => n.textContent);
}

/** @param {string} id */
function chip(id) {
  return /** @type {HTMLButtonElement} */ (body.querySelector(`[data-chip="${id}"]`));
}

describe('table', () => {
  test('count by the title, mode line, chips, 25 rows and the footer', async () => {
    await renderLimits(body, {}, { load: () => Promise.resolve(payload(demoRows())) });
    expect(texts('.vhead .limits-count')).toEqual(['38']);
    expect(texts('.limits-mode')).toEqual([
      'Channels not in the table: written without a range check.',
    ]);
    expect(texts('.limits-chips button')).toEqual([
      'All',
      'BR',
      'BTS',
      'SR',
      'Writes refused',
      'No max step',
      'Not listed',
    ]);
    expect(texts('thead th')).toEqual(['Channel', 'Min', 'Max', 'Max step', 'Unit']);
    expect(body.querySelectorAll('tr.limits-row')).toHaveLength(25);
    expect(texts('.limits-footer span')).toEqual(['25 of 38']);
    const more = /** @type {HTMLButtonElement} */ (body.querySelector('.limits-footer button'));
    expect(more.hidden).toBe(false);
    more.click();
    expect(body.querySelectorAll('tr.limits-row')).toHaveLength(38);
    expect(texts('.limits-footer span')).toEqual(['38 channels']);
    expect(more.hidden).toBe(true);
    expect(body.querySelectorAll('input:not([type="search"]), select, textarea')).toHaveLength(0);
  });

  test('numbers right-aligned, refused spans the numbers, no max step reads -', async () => {
    await renderLimits(body, {}, { load: () => Promise.resolve(payload(demoRows())) });
    chip('all').click();
    const input = /** @type {HTMLInputElement} */ (body.querySelector('.search input'));
    input.value = 'sr:';
    input.dispatchEvent(new Event('input'));
    const rf = /** @type {HTMLElement} */ (
      body.querySelector('tr[data-name="SR:RF:CAVITY:01:FREQUENCY:SP"]')
    );
    expect([...rf.children].map((c) => c.textContent)).toEqual([
      'SR:RF:CAVITY:01:FREQUENCY:SP',
      '500',
      '500.8',
      '0.01',
      'MHz',
    ]);
    expect(rf.children[1].className).toBe('num');
    const hcm = /** @type {HTMLElement} */ (
      body.querySelector('tr[data-name="SR:MAG:HCM:01:CURRENT:SP"]')
    );
    expect(hcm.children[3].textContent).toBe('-');
    const pump = /** @type {HTMLElement} */ (
      body.querySelector('tr[data-name="SR:VAC:ION-PUMP:01:VOLTAGE:SP"]')
    );
    expect([...pump.children].map((c) => c.textContent)).toEqual([
      'SR:VAC:ION-PUMP:01:VOLTAGE:SP',
      'writes refused',
      'unit unknown',
    ]);
    expect(pump.children[1].getAttribute('colspan')).toBe('3');
    expect(pump.children[1].className).toBe('warn');
  });

  test('chips and search filter the rows', async () => {
    await renderLimits(body, {}, { load: () => Promise.resolve(payload(demoRows())) });
    chip('refused').click();
    expect(texts('tr.limits-row td.mono')).toEqual(['SR:VAC:ION-PUMP:01:VOLTAGE:SP']);
    expect(chip('refused').getAttribute('aria-pressed')).toBe('true');
    expect(chip('all').getAttribute('aria-pressed')).toBe('false');
    chip('BR').click();
    expect(body.querySelectorAll('tr.limits-row')).toHaveLength(12);
    const input = /** @type {HTMLInputElement} */ (body.querySelector('.search input'));
    input.value = 'hcm:1';
    input.dispatchEvent(new Event('input'));
    expect(texts('tr.limits-row td.mono')).toEqual([
      'BR:MAG:HCM:10:CURRENT:SP',
      'BR:MAG:HCM:11:CURRENT:SP',
      'BR:MAG:HCM:12:CURRENT:SP',
    ]);
    expect(texts('.limits-footer span')).toEqual(['3 channels']);
  });

  test('a row with a description opens in place', async () => {
    await renderLimits(body, {}, { load: () => Promise.resolve(payload(demoRows())) });
    chip('SR').click();
    const rf = /** @type {HTMLElement} */ (
      body.querySelector('tr[data-name="SR:RF:CAVITY:01:FREQUENCY:SP"]')
    );
    rf.click();
    expect(texts('tr.limits-open')).toEqual(['RF cavity frequency setpoint']);
    /** @type {HTMLElement} */ (
      body.querySelector('tr[data-name="SR:RF:CAVITY:01:FREQUENCY:SP"]')
    ).click();
    expect(body.querySelector('tr.limits-open')).toBeNull();
  });

  test('a named channel deep in the table is brought into view, opened', async () => {
    await renderLimits(
      body,
      { name: 'SR:RF:CAVITY:01:FREQUENCY:SP' },
      { load: () => Promise.resolve(payload(demoRows())) }
    );
    expect(body.querySelectorAll('tr.limits-row')).toHaveLength(38);
    expect(texts('tr.limits-open')).toEqual(['RF cavity frequency setpoint']);
  });
});

describe('Not listed', () => {
  test('lists database channels page by page with empty number cells', async () => {
    /** @type {(q: string, offset: number) => Promise<NotListedPage>} */
    const loadNotListed = vi.fn((q, offset) =>
      Promise.resolve({
        available: true,
        total: 30,
        offset,
        next_offset: offset === 0 ? 25 : null,
        rows: Array.from({ length: offset === 0 ? 25 : 5 }, (_, i) => ({
          name: `SR:MAG:QD:${offset + i}:CURRENT:SP`,
          unit: null,
          unit_unknown: 'unit unknown',
          description: null,
        })),
      })
    );
    await renderLimits(
      body,
      {},
      { load: () => Promise.resolve(payload(demoRows())), loadNotListed }
    );
    chip('not-listed').click();
    await vi.waitFor(() => expect(body.querySelectorAll('tr.limits-row')).toHaveLength(25));
    expect(loadNotListed).toHaveBeenLastCalledWith('', 0, expect.anything());
    const first = /** @type {HTMLElement} */ (body.querySelector('tr.limits-row'));
    expect([...first.children].map((c) => c.textContent)).toEqual([
      'SR:MAG:QD:0:CURRENT:SP',
      '',
      '',
      '',
      'unit unknown',
    ]);
    expect(texts('.limits-footer span')).toEqual(['25 of 30']);
    /** @type {HTMLButtonElement} */ (body.querySelector('.limits-footer button')).click();
    await vi.waitFor(() => expect(body.querySelectorAll('tr.limits-row')).toHaveLength(30));
    expect(loadNotListed).toHaveBeenLastCalledWith('', 25, expect.anything());
    expect(texts('.limits-footer span')).toEqual(['30 channels']);
  });

  test('hidden without a channel database', async () => {
    const p = payload(demoRows(), {
      has_channel_database: false,
      words: {
        refused: 'writes refused',
        no_max_step: 'No max step',
        not_listed: null,
        unit_unknown: 'unit unknown',
      },
    });
    await renderLimits(body, {}, { load: () => Promise.resolve(p) });
    expect(chip('not-listed')).toBeNull();
  });
});

describe('small and empty tables', () => {
  test('three entries: three rows, no chips, no paging, footer "3 channels"', async () => {
    const rows = [row('SR:A'), row('BTS:B'), row('LN:C')];
    await renderLimits(body, {}, { load: () => Promise.resolve(payload(rows)) });
    expect(body.querySelectorAll('tr.limits-row')).toHaveLength(3);
    expect(body.querySelector('.limits-chips')).toBeNull();
    expect(texts('.limits-footer span')).toEqual(['3 channels']);
    expect(
      /** @type {HTMLButtonElement} */ (body.querySelector('.limits-footer button')).hidden
    ).toBe(true);
  });

  test('no entries: the mode-worded empty state, no table', async () => {
    const p = payload([], { empty: 'No limits file: every channel is written unchecked.' });
    await renderLimits(body, {}, { load: () => Promise.resolve(p) });
    expect(texts('.limits-empty')).toEqual(['No limits file: every channel is written unchecked.']);
    expect(body.querySelector('table')).toBeNull();
  });

  test('limits off reads amber above the mode line', async () => {
    const p = payload([row('SR:A')], { on: false, off: 'Limits are not checked.' });
    await renderLimits(body, {}, { load: () => Promise.resolve(p) });
    expect(texts('.limits-off.warn')).toEqual(['Limits are not checked.']);
  });

  test('a failed read shows a muted line', async () => {
    await renderLimits(body, {}, { load: () => Promise.reject(new Error('HTTP 500')) });
    expect(texts('.line.sec')).toEqual(['Channel limits unavailable.']);
  });
});

/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/draft.js').Staging} Staging */
/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/draft.js').DraftLine} DraftLine */

describe('proposing a change', () => {
  const RF = 'SR:RF:CAVITY:01:FREQUENCY:SP';

  /**
   * @param {{ lines?: DraftLine[], can_stage?: boolean }} [over]
   * @returns {Staging & { staged: Array<[string, any]> }}
   */
  function staging(over = {}) {
    /** @type {Array<[string, any]>} */
    const staged = [];
    const lines = over.lines ?? [];
    return {
      changes: {
        admin: false,
        can_stage: over.can_stage ?? true,
        no_tray:
          over.can_stage === false ? 'Proposed changes are not available on this login.' : null,
        copy: {
          tray: { proposed: 'proposed', add: 'Add to proposed changes' },
          marks: { loosens: 'LOOSENS', tightens: 'TIGHTENS', acts_outside: 'acts outside OSPREY' },
        },
      },
      line: (handle) => lines.find((l) => l.handle === handle) ?? null,
      error: () => null,
      stage: (handle, value) => void staged.push([handle, value]),
      staged,
    };
  }

  /** Rows as a login with a tray reads them: each with its change. */
  function proposableRows() {
    return demoRows().map((r) => ({
      ...r,
      change: {
        handle: `limits:${r.name}`,
        type: 'limits',
        values: [],
        current: { min_value: r.min, max_value: r.max, max_step: r.max_step, writable: r.writable },
        may_propose: true,
      },
    }));
  }

  /** @param {Staging} stage @param {Partial<import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/limits.js').LimitsSources>} [more] */
  async function open(stage, more = {}) {
    await renderLimits(
      body,
      { name: RF },
      { load: async () => payload(proposableRows()), staging: stage, ...more }
    );
    return /** @type {HTMLElement} */ (body.querySelector('.limit-editor'));
  }

  /** @param {HTMLElement} editor @param {string} name @param {string} value */
  function type(editor, name, value) {
    const input = /** @type {HTMLInputElement} */ (editor.querySelector(`input[name="${name}"]`));
    input.value = value;
    input.dispatchEvent(new Event('input'));
  }

  test('a row opens in place to its editor, filled with its entry', async () => {
    const editor = await open(staging());
    expect(editor.dataset.name).toBe(RF);
    const values = [...editor.querySelectorAll('.fields input')].map(
      (i) => /** @type {HTMLInputElement} */ (i).value
    );
    expect(values).toEqual(['500', '500.8', '0.01']);
    expect(texts('.limit-editor .acts button')).toEqual([
      'Remove from table',
      'Cancel',
      'Add to proposed changes',
    ]);
    const add = /** @type {HTMLButtonElement} */ (editor.querySelector('.add-change'));
    expect(add.disabled).toBe(true);
  });

  test('a changed field says what it was; Add stages the typed entry', async () => {
    const stage = staging();
    const editor = await open(stage);
    type(editor, 'max_step', '0.02');
    const notes = [...editor.querySelectorAll('.was')].map((n) => n.textContent);
    expect(notes).toEqual(['', '', 'was 0.01, x2']);
    /** @type {HTMLButtonElement} */ (editor.querySelector('.add-change')).click();
    expect(stage.staged).toEqual([
      [`limits:${RF}`, { min_value: 500, max_value: 500.8, max_step: 0.02, writable: true }],
    ]);
    expect(body.querySelector('.limit-editor')).toBeNull();
  });

  test('checked while typing: the problem shows and Add is off', async () => {
    const editor = await open(staging());
    type(editor, 'max_step', '5');
    const problem = /** @type {HTMLElement} */ (editor.querySelector('.limit-problem'));
    expect(problem.hidden).toBe(false);
    expect(problem.textContent).toBe('Max step must be above 0 and at most max - min.');
    expect(/** @type {HTMLButtonElement} */ (editor.querySelector('.add-change')).disabled).toBe(
      true
    );
    type(editor, 'min_value', '600');
    expect(problem.textContent).toBe('Min must be below max.');
  });

  test('writes refused stages a refused entry; remove stages none; Cancel closes', async () => {
    const stage = staging();
    let editor = await open(stage);
    const refused = /** @type {HTMLInputElement} */ (
      editor.querySelector('input[type="radio"][value="false"]')
    );
    refused.checked = true;
    refused.dispatchEvent(new Event('change'));
    /** @type {HTMLButtonElement} */ (editor.querySelector('.add-change')).click();
    editor = await open(stage);
    /** @type {HTMLButtonElement} */ (editor.querySelector('.remove')).click();
    editor = await open(stage);
    /** @type {HTMLButtonElement} */ (editor.querySelector('.cancel')).click();
    expect(body.querySelector('.limit-editor')).toBeNull();
    expect(stage.staged).toEqual([
      [`limits:${RF}`, { min_value: 500, max_value: 500.8, max_step: 0.01, writable: false }],
      [`limits:${RF}`, null],
    ]);
  });

  test('a staged row: old struck through beside the new value, and proposed with the marks', async () => {
    const lines = [
      {
        id: `limits:${RF}`,
        handle: `limits:${RF}`,
        old: null,
        new: { min_value: 500, max_value: 500.8, max_step: 0.02, writable: true },
        marks: ['loosens'],
        reason: '',
        drafted_by: 'person',
      },
    ];
    await renderLimits(
      body,
      { name: RF },
      { load: async () => payload(proposableRows()), staging: staging({ lines }) }
    );
    const tr = /** @type {HTMLElement} */ (body.querySelector(`tr.limits-row[data-name="${RF}"]`));
    const cells = [...tr.querySelectorAll('td.num')];
    expect(cells[2].querySelector('s')?.textContent).toBe('0.01');
    expect(cells[2].textContent).toBe('0.010.02');
    expect(cells[0].querySelector('s')).toBeNull();
    expect([...tr.querySelectorAll('.proposed > span')].map((n) => n.textContent)).toEqual([
      'proposed',
      'LOOSENS',
    ]);
    const editor = /** @type {HTMLElement} */ (body.querySelector('.limit-editor'));
    expect(
      /** @type {HTMLInputElement} */ (editor.querySelector('input[name="max_step"]')).value
    ).toBe('0.02');
  });

  test('a not-listed channel opens to an empty editor that adds it', async () => {
    const stage = staging();
    /** @type {NotListedPage} */
    const page = {
      available: true,
      total: 1,
      offset: 0,
      next_offset: null,
      rows: [
        {
          name: 'SR:MAG:QD:01:CURRENT:SP',
          unit: 'A',
          unit_unknown: null,
          description: null,
          change: {
            handle: 'limits:SR:MAG:QD:01:CURRENT:SP',
            type: 'limits',
            values: [],
            current: null,
            may_propose: true,
          },
        },
      ],
    };
    await renderLimits(
      body,
      { name: 'SR:MAG:QD:01:CURRENT:SP' },
      {
        load: async () => payload(proposableRows()),
        loadNotListed: async () => page,
        staging: stage,
      }
    );
    await vi.waitFor(() => expect(body.querySelector('tr.limits-row')).not.toBeNull());
    /** @type {HTMLElement} */ (body.querySelector('tr.limits-row')).click();
    const editor = /** @type {HTMLElement} */ (body.querySelector('.limit-editor'));
    expect(editor.querySelector('.remove')).toBeNull();
    type(editor, 'min_value', '-5');
    type(editor, 'max_value', '5');
    /** @type {HTMLButtonElement} */ (editor.querySelector('.add-change')).click();
    expect(stage.staged).toEqual([
      [
        'limits:SR:MAG:QD:01:CURRENT:SP',
        { min_value: -5, max_value: 5, max_step: null, writable: true },
      ],
    ]);
  });

  test('no tray: no editor, and the no-tray line', async () => {
    await renderLimits(
      body,
      { name: RF },
      { load: async () => payload(proposableRows()), staging: staging({ can_stage: false }) }
    );
    expect(body.querySelector('.limit-editor, input[type="text"]')).toBeNull();
    expect(texts('.no-tray')).toEqual(['Proposed changes are not available on this login.']);
  });
});
