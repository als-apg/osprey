/**
 * The shared diff renderer: a served text change drawn as one column, changed
 * words marked, folded runs as one gap row, and the line words every changes
 * screen shares (label, readers).
 */
import { describe, expect, it } from 'vitest';

import {
  hasDiff,
  lineLabel,
  readersPhrase,
  renderDiff,
} from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/diff.js';

/** @type {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/diff.js').TextDiff} */
const DIFF = {
  lines: [
    { kind: 'context', old_number: 1, new_number: 1, spans: [{ text: '# Notes', changed: false }] },
    { kind: 'gap' },
    {
      kind: 'removed',
      old_number: 7,
      new_number: null,
      spans: [
        { text: 'Answer ', changed: false },
        { text: 'briefly', changed: true },
      ],
    },
    {
      kind: 'added',
      old_number: null,
      new_number: 7,
      spans: [
        { text: 'Answer ', changed: false },
        { text: 'in full', changed: true },
      ],
    },
    { kind: 'added', old_number: null, new_number: 8, spans: [] },
  ],
  added: 2,
  removed: 1,
  summary: '2 lines added, 1 removed · 3 → 5 words',
};

describe('renderDiff', () => {
  it('draws one row per served row, in order, with the row kinds', () => {
    const box = renderDiff(DIFF);
    const rows = [...box.querySelectorAll('.diff-row')];
    expect(rows.map((r) => r.className)).toEqual([
      'diff-row diff-ctx',
      'diff-row diff-gap',
      'diff-row diff-del',
      'diff-row diff-add',
      'diff-row diff-add',
    ]);
  });

  it('numbers a removed row by its old line and every other row by its new line', () => {
    const rows = [...renderDiff(DIFF).querySelectorAll('.diff-row:not(.diff-gap)')];
    expect(rows.map((r) => r.querySelector('.n')?.textContent)).toEqual(['1', '7', '7', '8']);
  });

  it('marks exactly the changed words and keeps the rest as plain text', () => {
    const box = renderDiff(DIFF);
    expect([...box.querySelectorAll('mark')].map((m) => m.textContent)).toEqual([
      'briefly',
      'in full',
    ]);
    expect(box.querySelector('.diff-del .b')?.textContent).toBe('Answer briefly');
  });

  it('folds a gap to one empty row and draws no glyph text of its own', () => {
    const box = renderDiff(DIFF);
    const gap = box.querySelector('.diff-gap');
    expect(gap?.textContent).toBe('');
    for (const g of box.querySelectorAll('.g')) expect(g.textContent).toBe('');
  });

  it('shows the served summary sentence', () => {
    expect(renderDiff(DIFF).querySelector('.diff-summary')?.textContent).toBe(DIFF.summary);
    expect(renderDiff({ lines: [] }).querySelector('.diff-summary')).toBeNull();
  });

  it('draws span text as text, never as markup', () => {
    const box = renderDiff({
      lines: [{ kind: 'added', new_number: 1, spans: [{ text: '<b>x</b>', changed: true }] }],
    });
    expect(box.querySelector('b')).toBeNull();
    expect(box.querySelector('mark')?.textContent).toBe('<b>x</b>');
  });

  it('draws an empty line as an empty body', () => {
    const rows = renderDiff(DIFF).querySelectorAll('.diff-add');
    expect(rows[1].querySelector('.b')?.textContent).toBe('');
  });
});

describe('lineLabel', () => {
  const labels = new Map([['approval.mode', 'Approval mode']]);

  it('prefers the label the server gave the line', () => {
    expect(lineLabel({ handle: 'text:notes', label: 'Notes' }, labels)).toBe('Notes');
  });

  it('falls back to the row label by handle', () => {
    expect(lineLabel({ handle: 'approval.mode' }, labels)).toBe('Approval mode');
  });

  it('never falls back to the raw handle', () => {
    expect(lineLabel({ handle: 'person-text:alice' }, labels)).toBe('');
  });
});

describe('readersPhrase', () => {
  it('joins each reader as name-or-audience then what it reads, after the lead-in', () => {
    const line = {
      readers: [
        { name: 'Claude', audience: null, read: 'every turn' },
        { name: null, audience: 'the operators', read: null },
      ],
    };
    expect(readersPhrase(line, 'read by')).toBe('read by Claude every turn; the operators');
  });

  it('is null when the line names no readers', () => {
    expect(readersPhrase({ readers: [] }, 'read by')).toBeNull();
    expect(readersPhrase({}, 'read by')).toBeNull();
  });
});

describe('hasDiff', () => {
  it('is true only for a line carrying a served diff', () => {
    expect(hasDiff({ diff: DIFF })).toBe(true);
    expect(hasDiff({ diff: null })).toBe(false);
    expect(hasDiff({})).toBe(false);
  });
});
