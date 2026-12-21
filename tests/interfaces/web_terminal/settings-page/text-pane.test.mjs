// @ts-check
// @vitest-environment jsdom
/**
 * Unit tests for the settings page's text pane (settings-page/text-pane.js):
 *   npx vitest run tests/interfaces/web_terminal/settings-page/text-pane.test.mjs
 *
 * Formatted goes through the vendored marked and DOMPurify, loaded as the page's
 * `<script>` tags load them (the agent-links-vendored.test.mjs pattern). jsdom
 * rather than happy-dom: DOMPurify does not sanitise under happy-dom, so a
 * sanitiser assertion there proves nothing.
 */

import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { afterEach, beforeAll, beforeEach, describe, expect, test, vi } from 'vitest';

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
  TEXT_VIEW_KEY,
  drawText,
  mayLeaveText,
  resetTextEditor,
  textOf,
  textView,
} from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/text-pane.js';
import { resetDraft } from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/draft.js';
import { renderAssistant } from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/assistant.js';
import {
  groupAnchor,
  textAnchor,
} from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/tree.js';

/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/text-pane.js').Part} Part */
/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/text-pane.js').TextsPayload} TextsPayload */
/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/text-pane.js').WholeText} WholeText */

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../../..');

/** The published builds the vendor manifest pins, by their global's name. */
const BUILDS = Object.freeze({
  marked: 'node_modules/marked/marked.min.js',
  DOMPurify: 'node_modules/dompurify/dist/purify.min.js',
});

/**
 * Evaluate a UMD build as a classic `<script>` does, then take its global back
 * off so each test installs it through `vi.stubGlobal`.
 * @param {keyof typeof BUILDS} name
 */
function loadClassicScript(name) {
  const source = readFileSync(path.join(REPO_ROOT, BUILDS[name]), 'utf8');
  new Function('exports', 'module', 'define', 'require', source)();
  const g = /** @type {any} */ (globalThis);
  const lib = g[name];
  delete g[name];
  return lib;
}

const WORDS = {
  path: { home: 'Settings: the overview', separator: '›' },
  show_the_text: 'Show the text',
  formatted: 'Formatted',
  markdown: 'Markdown',
};

/** @returns {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/text-pane.js').Caption} */
function noCaption() {
  return { origin: null, only_with: null, absent: null, settings: [], fills: [], also_read_by: [] };
}

/**
 * @param {string} name
 * @param {Partial<Part>} [over]
 * @returns {Part}
 */
function part(name, over = {}) {
  return {
    name,
    title: null,
    shown: 'text',
    caption: noCaption(),
    mark: null,
    change: null,
    outline: [],
    ...over,
  };
}

/** @returns {{ text: WholeText, data: TextsPayload }} */
function instructions() {
  const parts = [
    part('facility', {
      group: 'everyone',
      outline: [
        { level: 1, heading: 'Facility' },
        { level: 2, heading: 'Time zone' },
      ],
      caption: { ...noCaption(), fills: ['Time zone'] },
    }),
    part('own-rules', {
      group: 'everyone',
      title: 'House rules',
      caption: { ...noCaption(), origin: 'this deployment’s own' },
    }),
    part('made', {
      group: 'main',
      shown: 'settings',
      caption: { ...noCaption(), settings: ['Write switch', 'Control target'] },
    }),
    part('logbook', {
      group: 'main',
      shown: 'absent',
      caption: {
        ...noCaption(),
        only_with: 'only for the logbook login',
        absent: 'this is not the logbook login',
      },
    }),
    {
      name: 'control',
      shown: 'gap',
      group: 'main',
      outline: [],
      mark: null,
      change: null,
      gap: {
        label: 'Other login roles',
        count: 2,
        reasons: ['this login does not work the control system', 'this is not the logbook login'],
        line: 'Other login roles (2): not here for this login.',
      },
    },
    part('shared', {
      group: 'main',
      outline: [{ level: 1, heading: 'Shared' }],
      caption: {
        ...noCaption(),
        also_read_by: [
          { name: 'channel-finder', audience: null, read: 'when a question calls for it' },
        ],
      },
    }),
    part('empty', { group: 'main' }),
  ];
  return {
    text: {
      kind: 'instructions',
      name: 'Instructions',
      title: 'Instructions',
      kind_word: 'read every session',
      path: ['Assistant'],
      header: {
        does: 'The rules and facts the assistant starts every session with.',
        who: 'Read at the start of each session by those each group’s title names; about 120 words.',
      },
      words: 120,
      parts,
    },
    data: {
      instructions: {
        groups: {
          everyone: { label: 'The assistant and every helper read' },
          main: { label: 'The assistant and the built-in general-purpose helper read' },
        },
        items: [
          {
            name: 'facility',
            body: '# Facility\n\nTimes are local.\n\n## Time zone\n\n- America/Los_Angeles\n- no DST games',
          },
          { name: 'own-rules', body: 'Be brief.' },
          { name: 'made', body: 'Writes are off.', origin: 'made from settings' },
          { name: 'logbook', body: '' },
          { name: 'control', body: '' },
          { name: 'shared', body: '# Shared\n\nAsk first.' },
          { name: 'empty', body: '' },
        ],
      },
      captions: {
        also_read_by: 'also read by',
        not_here: 'not here for this login, because',
        fills: 'filled in from',
      },
    },
  };
}

/** @type {HTMLElement} */
let body;
/** @type {{ marked: any, DOMPurify: any }} */
let real;

beforeAll(() => {
  real = { marked: loadClassicScript('marked'), DOMPurify: loadClassicScript('DOMPurify') };
});

beforeEach(() => {
  vi.stubGlobal('marked', real.marked);
  vi.stubGlobal('DOMPurify', real.DOMPurify);
  localStorage.clear();
  document.documentElement.removeAttribute('data-osprey-storage-scope');
  document.body.innerHTML =
    '<div id="settings-drawer"><div class="settings-pane">' +
    '<div class="vhead"><div class="vhead-title"><div class="settings-path">' +
    '<button class="back">Settings</button></div>' +
    '<span class="t-title">Assistant</span><button class="settings-info">?</button></div></div>' +
    '<div class="settings-detail"></div></div></div>';
  body = /** @type {HTMLElement} */ (document.querySelector('.settings-detail'));
});

afterEach(() => {
  vi.unstubAllGlobals();
  document.documentElement.removeAttribute('data-osprey-storage-scope');
});

/** @param {string} name */
function partEl(name) {
  return /** @type {HTMLElement} */ (body.querySelector(`[data-part="${name}"]`));
}

/** @param {string} view */
function choose(view) {
  /** @type {HTMLElement} */ (document.querySelector(`.text-view [data-view="${view}"]`)).click();
}

describe('Formatted through the vendored marked and DOMPurify', () => {
  test('real elements are drawn, and only then script, on* and iframe are gone', () => {
    const { text, data } = instructions();
    data.instructions.items[1].body = [
      '## Rules',
      '',
      '- first',
      '- second',
      '',
      '<script>window.ran = true</script>',
      '<img src="x" onerror="window.ran = true">',
      '<iframe src="https://example.org"></iframe>',
    ].join('\n');
    drawText(body, text, data, WORDS);
    const own = partEl('own-rules');
    expect(own.querySelector('h2')?.textContent).toBe('Rules');
    expect([...own.querySelectorAll('ul > li')].map((li) => li.textContent)).toEqual([
      'first',
      'second',
    ]);
    expect(own.querySelector('script')).toBeNull();
    expect(own.querySelector('iframe')).toBeNull();
    const withHandlers = [...own.querySelectorAll('*')].filter((node) =>
      [...node.attributes].some((attr) => attr.name.startsWith('on'))
    );
    expect(withHandlers).toEqual([]);
    expect(/** @type {any} */ (window).ran).toBeUndefined();
  });

  test('without the libraries a text is drawn as text, never as markup', () => {
    vi.stubGlobal('marked', undefined);
    vi.stubGlobal('DOMPurify', undefined);
    const { text, data } = instructions();
    data.instructions.items[1].body = '<b>bold</b>';
    drawText(body, text, data, WORDS);
    expect(partEl('own-rules').querySelector('b')).toBeNull();
    expect(partEl('own-rules').textContent).toContain('<b>bold</b>');
  });
});

/** The title row over the pane. */
function titleRow() {
  return /** @type {HTMLElement} */ (document.querySelector('.settings-pane > .vhead'));
}

describe('the title row', () => {
  test('the path line, then the text’s own title with its kind beside it', () => {
    const { text, data } = instructions();
    text.title = 'channel-finder';
    text.kind_word = 'helper';
    text.path = ['Assistant', 'Helpers'];
    drawText(body, text, data, WORDS);
    const row = titleRow();
    expect(row.classList.contains('text-title-row')).toBe(true);
    expect(row.querySelector('.settings-path')?.textContent).toBe('Settings›Assistant›Helpers');
    expect(row.querySelector('.settings-path .back')?.textContent).toBe('Settings');
    expect(texts('.settings-path .step')).toEqual([]);
    expect([...row.querySelectorAll('.settings-path .step')].map((s) => s.textContent)).toEqual([
      'Assistant',
      'Helpers',
    ]);
    expect(row.querySelector('.text-name')?.textContent).toBe('channel-finder');
    expect(row.querySelector('.text-kind')?.textContent).toBe('helper');
    expect(row.querySelector('.settings-info')).toBeNull();
  });

  test('Formatted | Markdown stands at the right of the title row, not in the text', () => {
    const { text, data } = instructions();
    drawText(body, text, data, WORDS);
    const row = titleRow();
    expect(row.lastElementChild?.classList.contains('text-view')).toBe(true);
    expect(body.querySelector('.text-view')).toBeNull();
  });

  test('drawn again, the path keeps one set of steps', () => {
    const { text, data } = instructions();
    drawText(body, text, data, WORDS);
    drawText(body, text, data, WORDS);
    expect(titleRow().querySelectorAll('.settings-path .step')).toHaveLength(1);
    expect(titleRow().querySelectorAll('.text-view')).toHaveLength(1);
  });

  test('without a title row the switch stands over the header', () => {
    titleRow().remove();
    const { text, data } = instructions();
    drawText(body, text, data, WORDS);
    expect(body.querySelector('.settings-text > .text-view')).not.toBeNull();
  });
});

describe('the header', () => {
  test('two served lines: what it does, then who reads it, when and about how many words', () => {
    const { text, data } = instructions();
    drawText(body, text, data, WORDS);
    const lines = [
      .../** @type {NodeListOf<HTMLElement>} */ (body.querySelectorAll('.text-head > *')),
    ];
    expect(lines.map((line) => [line.tagName, line.textContent])).toEqual([
      ['DIV', 'The rules and facts the assistant starts every session with.'],
      [
        'DIV',
        'Read at the start of each session by those each group’s title names; about 120 words.',
      ],
    ]);
    expect(body.querySelector('.text-head')?.textContent).not.toContain('…');
  });

  test('a header line missing from the payload draws no line', () => {
    const { text, data } = instructions();
    text.header.does = '';
    drawText(body, text, data, WORDS);
    expect(body.querySelectorAll('.text-head > *')).toHaveLength(1);
  });

  test('a long header is kept whole', () => {
    const { text, data } = instructions();
    text.header.does = 'word '.repeat(80).trim();
    drawText(body, text, data, WORDS);
    expect(body.querySelector('.text-does')?.textContent).toBe(text.header.does);
  });
});

describe('Formatted | Markdown', () => {
  test('a group of two pressed buttons in served words, Formatted first', () => {
    const { text, data } = instructions();
    drawText(body, text, data, WORDS);
    const seg = /** @type {HTMLElement} */ (document.querySelector('.text-view'));
    expect(seg.getAttribute('role')).toBe('group');
    expect(seg.getAttribute('aria-label')).toBe('Show the text');
    const buttons = [...seg.querySelectorAll('button')];
    expect(buttons.map((b) => b.textContent)).toEqual(['Formatted', 'Markdown']);
    expect(buttons.map((b) => b.getAttribute('aria-pressed'))).toEqual(['true', 'false']);
  });

  test('Markdown shows the text as written, as text', () => {
    const { text, data } = instructions();
    data.instructions.items[1].body = 'Be <b>brief</b>.';
    drawText(body, text, data, WORDS);
    choose('markdown');
    const raw = /** @type {HTMLElement} */ (partEl('facility').querySelector('pre.text-raw'));
    expect(raw.textContent).toBe(data.instructions.items[0].body);
    expect(partEl('own-rules').textContent).toContain('Be <b>brief</b>.');
    expect(partEl('own-rules').querySelector('b')).toBeNull();
    expect(
      [...document.querySelectorAll('.text-view button')].map((b) => b.getAttribute('aria-pressed'))
    ).toEqual(['false', 'true']);
  });

  test('the choice is remembered and the next text opens in it', () => {
    const { text, data } = instructions();
    drawText(body, text, data, WORDS);
    choose('markdown');
    expect(textView()).toBe('markdown');
    drawText(body, text, data, WORDS);
    expect(body.querySelector('pre.text-raw')).not.toBeNull();
    expect(body.querySelector('.text-md')).toBeNull();
  });

  test('two storage scopes on one document each keep their own choice', () => {
    const { text, data } = instructions();
    const root = document.documentElement;
    root.setAttribute('data-osprey-storage-scope', 'alice');
    drawText(body, text, data, WORDS);
    choose('markdown');
    root.setAttribute('data-osprey-storage-scope', 'carol');
    expect(textView()).toBe('formatted');
    drawText(body, text, data, WORDS);
    expect(body.querySelector('.text-md')).not.toBeNull();
    root.setAttribute('data-osprey-storage-scope', 'alice');
    expect(textView()).toBe('markdown');
    expect(localStorage.getItem(`${TEXT_VIEW_KEY}--alice`)).toBe('markdown');
    expect(localStorage.getItem(`${TEXT_VIEW_KEY}--carol`)).toBeNull();
  });
});

describe('the whole text, in reading order', () => {
  test('parts and group openings in order, each with the anchor its tree row names', () => {
    const { text, data } = instructions();
    drawText(body, text, data, WORDS);
    const anchors = [
      .../** @type {NodeListOf<HTMLElement>} */ (body.querySelectorAll('.text-doc > [data-toc]')),
    ].map((node) => node.dataset.toc);
    expect(anchors).toEqual([
      groupAnchor('everyone'),
      textAnchor('facility'),
      textAnchor('own-rules'),
      groupAnchor('main'),
      textAnchor('made'),
      textAnchor('logbook'),
      textAnchor('control'),
      textAnchor('shared'),
    ]);
    expect(texts('.text-group')).toEqual([
      'The assistant and every helper read',
      'The assistant and the built-in general-purpose helper read',
    ]);
  });

  test('a heading carries its anchor in both views; the opening heading is its part’s row', () => {
    const { text, data } = instructions();
    drawText(body, text, data, WORDS);
    const formatted = partEl('facility');
    expect(formatted.querySelector('h1')?.hasAttribute('data-toc')).toBe(false);
    expect(formatted.querySelector('h2')?.dataset.toc).toBe(textAnchor('facility', 'Time zone'));
    choose('markdown');
    const raw = [
      .../** @type {NodeListOf<HTMLElement>} */ (partEl('facility').querySelectorAll('[data-toc]')),
    ];
    expect(raw.map((node) => [node.textContent, node.dataset.toc])).toEqual([
      ['## Time zone', textAnchor('facility', 'Time zone')],
    ]);
  });

  test('a part with nothing to show draws no box', () => {
    const { text, data } = instructions();
    drawText(body, text, data, WORDS);
    expect(partEl('empty')).toBeNull();
    for (const section of body.querySelectorAll('.text-part')) {
      expect(section.textContent?.trim()).not.toBe('');
    }
  });
});

/** @param {string} selector */
function texts(selector) {
  return [...body.querySelectorAll(selector)].map((node) => node.textContent);
}

describe('captions', () => {
  test('each kind of caption in the payload’s words', () => {
    const { text, data } = instructions();
    drawText(body, text, data, WORDS);
    /** @param {string} name */
    const cap = (name) => partEl(name).querySelector('.text-cap')?.textContent ?? null;
    expect(cap('facility')).toBe('filled in from Time zone');
    expect(cap('own-rules')).toBe('House rules · this deployment’s own');
    expect(cap('made')).toBe('made from settings: Write switch, Control target');
    expect(cap('logbook')).toBe(
      'only for the logbook login · not here for this login, because this is not the logbook login'
    );
    expect(cap('shared')).toBe('also read by channel-finder when a question calls for it');
    expect(partEl('own-rules').querySelector('.text-cap .ct')?.textContent).toBe('House rules');
  });

  test('a made-from-settings part is shaded; an absent part is greyed with no text', () => {
    const { text, data } = instructions();
    drawText(body, text, data, WORDS);
    expect(partEl('made').classList.contains('made')).toBe(true);
    expect(partEl('logbook').classList.contains('absent')).toBe(true);
    expect(partEl('logbook').querySelector('.text-md, .text-raw')).toBeNull();
  });

  test('a run not here is one greyed line, its reasons in the tooltip', () => {
    const { text, data } = instructions();
    drawText(body, text, data, WORDS);
    const gap = partEl('control');
    expect(gap.classList.contains('text-gap')).toBe(true);
    expect(gap.children).toHaveLength(0);
    expect(gap.textContent).toBe('Other login roles (2): not here for this login.');
    expect(gap.title).toBe(
      'not here for this login, because this login does not work the control system; this is not the logbook login'
    );
  });

  test('a part with a heading shows no title caption', () => {
    const { text, data } = instructions();
    text.parts[0].title = 'Facility facts';
    drawText(body, text, data, WORDS);
    expect(partEl('facility').querySelector('.ct')).toBeNull();
  });
});

describe('textOf', () => {
  /** @type {TextsPayload} */
  const data = {
    instructions: { items: [] },
    texts: [
      {
        kind: 'instructions',
        name: 'Instructions',
        header: { does: '', who: '' },
        parts: [part('a')],
      },
      {
        kind: 'helper',
        name: 'finder',
        header: { does: '', who: '' },
        parts: [part('b')],
      },
      {
        kind: 'skill',
        name: 'finder',
        header: { does: '', who: '' },
        parts: [part('b')],
      },
    ],
  };

  test('by kind, by kind and name, and by a part of its kind', () => {
    expect(textOf(data, { kind: 'instructions' })?.name).toBe('Instructions');
    expect(textOf(data, { kind: 'skill', name: 'finder' })?.kind).toBe('skill');
    expect(textOf(data, { kind: 'helper', part: 'b' })?.kind).toBe('helper');
    expect(textOf(data, { kind: 'helper', name: 'nobody' })).toBeNull();
    expect(textOf(data, { kind: 'helper' })).toBeNull();
  });
});

// ---------------------------------------------------------------------------
// The in-place editor
// ---------------------------------------------------------------------------

const FRAME = {
  ...WORDS,
  request_a_change: 'Request a change',
  change_the_text: 'Change the text',
  edit_again: 'Edit again',
  undo: 'Undo',
  before_after: 'Before and after',
  hide_before_after: 'Hide before and after',
  made_from_settings: 'Change those settings, not the text.',
  editing: 'Editing the Markdown',
  no_change_yet: 'No change yet',
  cancel: 'Cancel',
  safety: 'Safety: the admin types its name to accept this change.',
  unsaved: 'You have an unsaved change to this text. Discard it?',
};

/** The raw Markdown of the house rules, a fill-in as written. */
const OWN_SOURCE = 'Be brief at {facility_name}.';

/**
 * @param {boolean} admin
 * @returns {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/draft.js').ChangesOverview}
 */
function changesFor(admin) {
  return /** @type {any} */ ({
    admin,
    can_stage: true,
    no_tray: null,
    copy: { tray: { proposed: 'proposed', add: 'Add to proposed changes' }, marks: {} },
  });
}

/**
 * The Instructions with the house rules and the shared part changeable; the
 * shared part is a safety part owned by this login.
 * @param {{ mayPropose?: boolean }} [opts]
 */
function editable(opts = {}) {
  const { text, data } = instructions();
  const items = data.instructions.items;
  const own = /** @type {any} */ (items.find((item) => item.name === 'own-rules'));
  own.body = 'Be brief at Example Research Facility.';
  own.change = {
    handle: 'text:own-rules',
    type: 'text',
    values: [],
    current: OWN_SOURCE,
    may_propose: opts.mayPropose ?? true,
    who_can_change: 'The admin can change this.',
  };
  const shared = /** @type {any} */ (items.find((item) => item.name === 'shared'));
  shared.safety = 'Safety: the admin types its name to accept this change.';
  shared.change = {
    handle: 'person-text:alice',
    type: 'text',
    values: [],
    current: '# Shared\n\nAsk first.',
    strict: true,
    may_propose: true,
  };
  const made = /** @type {any} */ (items.find((item) => item.name === 'made'));
  made.change = { handle: 'text:made', type: 'text', values: [], current: 'x', may_propose: true };
  return { text, data };
}

/** @type {Array<{ url: string, init: RequestInit | undefined }>} */
let calls;
/** @type {any[]} */
let served;
/** @type {(handle: string, value: string) => { status: number, body: any }} */
let stageAnswer;

/**
 * @param {string} handle
 * @param {string} value
 */
function stagedLine(handle, value) {
  return {
    id: `line-${handle}`,
    handle,
    old: null,
    new: null,
    marks: [],
    reason: '',
    drafted_by: 'person',
    diff: {
      summary: '1 line changed',
      lines: [
        { kind: 'removed', old_number: 1, spans: [{ text: OWN_SOURCE, changed: true }] },
        { kind: 'added', new_number: 1, spans: [{ text: value, changed: true }] },
      ],
    },
  };
}

/** Let the stubbed answers arrive. */
async function settle() {
  for (let i = 0; i < 5; i++) await new Promise((resolve) => setTimeout(resolve, 0));
}

/**
 * @param {string} name
 * @param {string} word
 */
function buttonIn(name, word) {
  return /** @type {HTMLButtonElement | undefined} */ (
    [...partEl(name).querySelectorAll('button')].find((b) => b.textContent === word)
  );
}

/** @param {string} name */
function areaIn(name) {
  return /** @type {HTMLTextAreaElement | null} */ (partEl(name).querySelector('textarea'));
}

/**
 * @param {string} name
 * @param {string} value
 */
function type(name, value) {
  const area = /** @type {HTMLTextAreaElement} */ (areaIn(name));
  area.value = value;
  area.dispatchEvent(new Event('input'));
}

describe('the in-place editor', () => {
  /** @type {ReturnType<typeof vi.fn>} */
  let registerUnsavedGuard;

  beforeEach(() => {
    resetDraft();
    resetTextEditor();
    streams.length = 0;
    calls = [];
    served = [];
    stageAnswer = (handle, value) => ({
      status: 200,
      body: { line: stagedLine(handle, value), removed: false },
    });
    vi.stubGlobal(
      'fetch',
      vi.fn(async (/** @type {string} */ url, /** @type {RequestInit | undefined} */ init) => {
        calls.push({ url, init });
        /** @type {{ status: number, body: any }} */
        let answer = { status: 200, body: { lines: served } };
        if (url.endsWith('/draft-line')) {
          const sent = JSON.parse(String(init?.body));
          answer = stageAnswer(sent.handle, sent.new);
          if (answer.body?.line) served = [answer.body.line];
        } else if (init?.method === 'DELETE') {
          served = [];
          answer = { status: 200, body: { removed: true } };
        }
        return {
          ok: answer.status < 400,
          status: answer.status,
          statusText: answer.status < 400 ? 'OK' : 'Refused',
          json: async () => answer.body,
        };
      })
    );
    registerUnsavedGuard = vi.fn();
    /** @type {any} */ (document.getElementById('settings-drawer')).registerUnsavedGuard =
      registerUnsavedGuard;
  });

  afterEach(() => {
    resetTextEditor();
    resetDraft();
  });

  /**
   * @param {boolean} admin
   * @param {{ mayPropose?: boolean }} [opts]
   */
  async function draw(admin, opts) {
    const { text, data } = editable(opts);
    drawText(body, text, data, FRAME, changesFor(admin));
    await settle();
  }

  test('a regular login is offered "Request a change", the admin "Change the text"', async () => {
    await draw(false);
    const ask = buttonIn('own-rules', 'Request a change');
    expect(ask).toBeTruthy();
    expect(ask?.classList.contains('primary')).toBe(false);
    expect(buttonIn('own-rules', 'Change the text')).toBeUndefined();
    expect(partEl('own-rules').tabIndex).toBe(0);

    await draw(true);
    const change = buttonIn('own-rules', 'Change the text');
    expect(change).toBeTruthy();
    expect(change?.classList.contains('primary')).toBe(false);
    expect(partEl('own-rules').querySelectorAll('.text-edge')).toHaveLength(1);
    expect(buttonIn('own-rules', 'Request a change')).toBeUndefined();
  });

  test('a made-from-settings part says to change the settings; an absent part offers nothing', async () => {
    await draw(true);
    expect(partEl('made').querySelector('button')).toBeNull();
    expect(partEl('made').textContent).toContain('Change those settings, not the text.');
    expect(partEl('logbook').querySelector('.text-edge')).toBeNull();
    expect(body.querySelector('[data-part="control"] button')).toBeNull();
    expect(partEl('facility').querySelector('.text-edge')).toBeNull();
  });

  test('no editor without staging, or for a part the login may not propose', async () => {
    const { text, data } = editable();
    drawText(body, text, data, FRAME);
    expect(body.querySelector('.text-edge')).toBeNull();
    expect(body.textContent).not.toContain('Change those settings');

    await draw(false, { mayPropose: false });
    expect(partEl('own-rules').querySelector('.text-edge')).toBeNull();
  });

  test('opens the raw Markdown in place, fill-ins as written, add off until it changes', async () => {
    await draw(false);
    buttonIn('own-rules', 'Request a change')?.click();
    const area = areaIn('own-rules');
    expect(area?.value).toBe(OWN_SOURCE);
    expect(document.activeElement).toBe(area);
    expect(partEl('own-rules').textContent).toContain('Editing the Markdown');
    expect(partEl('own-rules').textContent).toContain('No change yet');
    expect(partEl('own-rules').querySelector('.text-md')).toBeNull();
    const add = /** @type {HTMLButtonElement} */ (buttonIn('own-rules', 'Add to proposed changes'));
    expect(add.disabled).toBe(true);

    type('own-rules', 'Be kind at {facility_name}.');
    expect(add.disabled).toBe(false);
    expect(partEl('own-rules').textContent).not.toContain('No change yet');

    type('own-rules', OWN_SOURCE);
    expect(add.disabled).toBe(true);
  });

  test('Cancel closes the editor and returns the focus to the part', async () => {
    await draw(false);
    buttonIn('own-rules', 'Request a change')?.click();
    type('own-rules', 'changed');
    buttonIn('own-rules', 'Cancel')?.click();
    expect(areaIn('own-rules')).toBeNull();
    expect(document.activeElement).toBe(partEl('own-rules'));
    expect(calls.some((c) => c.url.endsWith('/draft-line'))).toBe(false);
  });

  test('stages through the served handle, then shows Edit again, the before and after and Undo', async () => {
    await draw(true);
    buttonIn('own-rules', 'Change the text')?.click();
    type('own-rules', 'Be kind at {facility_name}.');
    buttonIn('own-rules', 'Add to proposed changes')?.click();
    await settle();

    const post = calls.find((c) => c.url.endsWith('/draft-line'));
    expect(JSON.parse(String(post?.init?.body))).toEqual({
      handle: 'text:own-rules',
      new: 'Be kind at {facility_name}.',
      reason: '',
    });
    expect(areaIn('own-rules')).toBeNull();
    expect(buttonIn('own-rules', 'Edit again')).toBeTruthy();
    expect(buttonIn('own-rules', 'Undo')).toBeTruthy();
    const diff = partEl('own-rules').querySelector('.settings-diff');
    expect(diff?.textContent).toContain('Be kind at {facility_name}.');
    expect(diff?.textContent).toContain('1 line changed');

    buttonIn('own-rules', 'Hide before and after')?.click();
    expect(partEl('own-rules').querySelector('.settings-diff')).toBeNull();
    buttonIn('own-rules', 'Before and after')?.click();
    expect(partEl('own-rules').querySelector('.settings-diff')).not.toBeNull();
  });

  test('Edit again opens the staged Markdown, not the source', async () => {
    await draw(true);
    buttonIn('own-rules', 'Change the text')?.click();
    type('own-rules', 'Staged words.');
    buttonIn('own-rules', 'Add to proposed changes')?.click();
    await settle();
    buttonIn('own-rules', 'Edit again')?.click();
    expect(areaIn('own-rules')?.value).toBe('Staged words.');
  });

  test("a login's own text stages under its person-text handle", async () => {
    await draw(false);
    buttonIn('shared', 'Request a change')?.click();
    type('shared', '# Shared\n\nAsk twice.');
    buttonIn('shared', 'Add to proposed changes')?.click();
    await settle();
    const post = calls.find((c) => c.url.endsWith('/draft-line'));
    expect(JSON.parse(String(post?.init?.body)).handle).toBe('person-text:alice');
  });

  test('Undo drops the staged line', async () => {
    await draw(true);
    buttonIn('own-rules', 'Change the text')?.click();
    type('own-rules', 'Staged words.');
    buttonIn('own-rules', 'Add to proposed changes')?.click();
    await settle();
    buttonIn('own-rules', 'Undo')?.click();
    await settle();
    const drop = calls.find((c) => c.init?.method === 'DELETE');
    expect(drop?.url).toContain('/draft/line-text%3Aown-rules');
    expect(buttonIn('own-rules', 'Change the text')).toBeTruthy();
    expect(partEl('own-rules').querySelector('.settings-diff')).toBeNull();
  });

  test('a safety part says the admin types its name to accept', async () => {
    await draw(false);
    buttonIn('shared', 'Request a change')?.click();
    expect(partEl('shared').querySelector('.text-safety')?.textContent).toBe(FRAME.safety);
    buttonIn('shared', 'Cancel')?.click();
    buttonIn('own-rules', 'Request a change')?.click();
    expect(partEl('own-rules').querySelector('.text-safety')).toBeNull();
  });

  test("a refusal keeps the editor open with the server's sentence", async () => {
    stageAnswer = () => ({ status: 403, body: { detail: 'Only the admin changes this text.' } });
    await draw(false);
    buttonIn('own-rules', 'Request a change')?.click();
    type('own-rules', 'Refused words.');
    buttonIn('own-rules', 'Add to proposed changes')?.click();
    await settle();
    expect(areaIn('own-rules')?.value).toBe('Refused words.');
    expect(partEl('own-rules').textContent).toContain('Only the admin changes this text.');
  });

  test('switching Formatted | Markdown keeps the open edit', async () => {
    await draw(false);
    buttonIn('own-rules', 'Request a change')?.click();
    type('own-rules', 'Half typed');
    choose('markdown');
    expect(areaIn('own-rules')?.value).toBe('Half typed');
  });

  test('an unsaved edit is guarded with the served sentence; a clean one is not', async () => {
    const confirm = vi.fn(() => false);
    vi.stubGlobal('confirm', confirm);
    await draw(false);
    expect(registerUnsavedGuard).toHaveBeenCalledWith(mayLeaveText);

    buttonIn('own-rules', 'Request a change')?.click();
    expect(mayLeaveText()).toBe(true);
    expect(confirm).not.toHaveBeenCalled();

    type('own-rules', 'Unsaved words.');
    expect(mayLeaveText()).toBe(false);
    expect(confirm).toHaveBeenCalledWith(FRAME.unsaved);
    expect(areaIn('own-rules')?.value).toBe('Unsaved words.');

    confirm.mockReturnValue(true);
    expect(mayLeaveText()).toBe(true);
    expect(mayLeaveText()).toBe(true);
    expect(confirm).toHaveBeenCalledTimes(2);
  });

  test('closing the drawer forgets the edit', async () => {
    const confirm = vi.fn(() => false);
    vi.stubGlobal('confirm', confirm);
    await draw(false);
    buttonIn('own-rules', 'Request a change')?.click();
    type('own-rules', 'Unsaved words.');
    document.getElementById('settings-drawer')?.dispatchEvent(new Event('drawer:close'));
    expect(mayLeaveText()).toBe(true);
    expect(confirm).not.toHaveBeenCalled();
  });

  test('opening another part while an edit is unsaved asks first', async () => {
    const confirm = vi.fn(() => false);
    vi.stubGlobal('confirm', confirm);
    await draw(false);
    buttonIn('own-rules', 'Request a change')?.click();
    type('own-rules', 'Unsaved words.');
    buttonIn('shared', 'Request a change')?.click();
    expect(confirm).toHaveBeenCalledWith(FRAME.unsaved);
    expect(areaIn('shared')).toBeNull();
    expect(areaIn('own-rules')?.value).toBe('Unsaved words.');
  });

  test('the Assistant detail draws a named text with the overview’s changes', async () => {
    const { text, data } = editable();
    const payload = /** @type {any} */ ({ ...data, texts: [text] });
    await renderAssistant(
      body,
      /** @type {any} */ ({
        kind: 'instructions',
        overview: { frame: FRAME, changes: changesFor(false) },
      }),
      async () => payload
    );
    await settle();
    expect(buttonIn('own-rules', 'Request a change')).toBeTruthy();
  });

  test('a line staged before the page loaded offers no editor on the source, only its diff and Undo', async () => {
    served = [stagedLine('text:own-rules', 'Staged elsewhere.')];
    await draw(true);
    expect(buttonIn('own-rules', 'Edit again')).toBeUndefined();
    expect(buttonIn('own-rules', 'Change the text')).toBeUndefined();
    expect(buttonIn('own-rules', 'Undo')).toBeTruthy();
    expect(partEl('own-rules').querySelector('.settings-diff')?.textContent).toContain(
      'Staged elsewhere.'
    );
  });

  test('drawing the same text again keeps an open edit; another text drops it', async () => {
    const confirm = vi.fn(() => false);
    vi.stubGlobal('confirm', confirm);
    await draw(false);
    buttonIn('own-rules', 'Request a change')?.click();
    type('own-rules', 'Half typed');
    await draw(false);
    expect(areaIn('own-rules')?.value).toBe('Half typed');

    const { text, data } = editable();
    drawText(body, { ...text, name: 'Other' }, data, FRAME, changesFor(false));
    expect(areaIn('own-rules')).toBeNull();
    expect(mayLeaveText()).toBe(true);
    expect(confirm).not.toHaveBeenCalled();
  });

  test("a refused Undo keeps the line and shows the server's sentence", async () => {
    await draw(true);
    buttonIn('own-rules', 'Change the text')?.click();
    type('own-rules', 'Staged words.');
    buttonIn('own-rules', 'Add to proposed changes')?.click();
    await settle();
    const fetchOk = /** @type {any} */ (globalThis.fetch);
    vi.stubGlobal(
      'fetch',
      vi.fn(async (/** @type {string} */ url, /** @type {RequestInit | undefined} */ init) =>
        init?.method === 'DELETE'
          ? {
              ok: false,
              status: 409,
              statusText: 'Refused',
              json: async () => ({ detail: 'This line is under review.' }),
            }
          : fetchOk(url, init)
      )
    );
    buttonIn('own-rules', 'Undo')?.click();
    await settle();
    expect(buttonIn('own-rules', 'Undo')).toBeTruthy();
    expect(partEl('own-rules').textContent).toContain('This line is under review.');
  });

  test('without the served unsaved sentence no editor is offered', async () => {
    const { text, data } = editable();
    const words = /** @type {any} */ ({ ...FRAME, unsaved: undefined });
    drawText(body, text, data, words, changesFor(true));
    await settle();
    expect(buttonIn('own-rules', 'Change the text')).toBeUndefined();
  });
});
