// @ts-check
/* OSPREY Web Terminal — Settings page: a proposed text change, drawn
 *
 * One column, line by line: a removed line, an added line or an unchanged
 * line around a change, each with its line number, and the words that
 * changed marked inside it. A run of unchanged lines far from any change
 * folds to one gap row. The server builds the diff (`view.diff`) and its
 * summary sentence; this module only draws them, and draws every word as
 * text, never as markup. The minus, plus and gap glyphs come from the
 * stylesheet, so the drawn text holds only the file's own words.
 *
 * The line words every changes screen shares live here too: a line's label
 * is the one the server gave the line, else the row's label, never the
 * internal handle; a text line names who reads it in the served words.
 */

import { el } from '/design-system/js/dom.js';

/**
 * One drawn piece of a diff row: its text and whether it changed.
 * @typedef {{ text: string, changed: boolean }} DiffSpan
 */

/**
 * One row of a diff: a removed, added or unchanged line, or a fold.
 * @typedef {{
 *   kind: 'context' | 'removed' | 'added' | 'gap',
 *   old_number?: number | null,
 *   new_number?: number | null,
 *   spans?: DiffSpan[],
 * }} DiffRow
 */

/**
 * A text change as the server serves it.
 * @typedef {{
 *   lines: DiffRow[],
 *   added?: number,
 *   removed?: number,
 *   words_before?: number,
 *   words_after?: number,
 *   summary?: string,
 * }} TextDiff
 */

/**
 * Who reads a text, as the server words it.
 * @typedef {{ name?: string | null, audience?: string | null, read?: string | null }} LineReader
 */

const ROW_CLASS = { removed: 'del', added: 'add', context: 'ctx' };

/**
 * A text change as one column of numbered rows, changed words marked.
 * @param {TextDiff} diff
 * @returns {HTMLElement}
 */
export function renderDiff(diff) {
  const box = el('div', 'settings-diff');
  if (typeof diff?.summary === 'string' && diff.summary) {
    const summary = el('div', 'diff-summary');
    summary.textContent = diff.summary;
    box.appendChild(summary);
  }
  const rows = el('div', 'diff-rows');
  for (const row of Array.isArray(diff?.lines) ? diff.lines : []) {
    if (row?.kind === 'gap') {
      rows.appendChild(el('div', 'diff-row diff-gap'));
      continue;
    }
    const cls = ROW_CLASS[/** @type {'removed'|'added'|'context'} */ (row?.kind)] ?? 'ctx';
    const line = el('div', `diff-row diff-${cls}`);
    const number = el('span', 'n');
    const at = row.kind === 'removed' ? row.old_number : row.new_number;
    number.textContent = typeof at === 'number' ? String(at) : '';
    const body = el('span', 'b');
    for (const span of Array.isArray(row.spans) ? row.spans : []) {
      if (span?.changed) {
        const mark = el('mark', '');
        mark.textContent = String(span.text ?? '');
        body.appendChild(mark);
      } else {
        body.appendChild(document.createTextNode(String(span?.text ?? '')));
      }
    }
    line.append(number, el('span', 'g'), body);
    rows.appendChild(line);
  }
  box.appendChild(rows);
  return box;
}

/**
 * The label a line is drawn under: the line's own served label, else the
 * row's label by handle, else nothing; never the handle itself.
 * @param {{ handle: string, label?: string | null }} line
 * @param {Map<string, string>} labels
 * @returns {string}
 */
export function lineLabel(line, labels) {
  if (typeof line?.label === 'string' && line.label) return line.label;
  return labels.get(line?.handle) ?? '';
}

/**
 * Who reads a text line, after the served lead-in ("read by …"), or null
 * when the line names no readers.
 * @param {{ readers?: LineReader[] | null }} line
 * @param {string | undefined} readBy
 * @returns {string | null}
 */
export function readersPhrase(line, readBy) {
  const readers = Array.isArray(line?.readers) ? line.readers : [];
  const phrases = readers
    .map((r) => [r?.name ?? r?.audience, r?.read].filter(Boolean).join(' '))
    .filter(Boolean);
  if (!phrases.length) return null;
  return [readBy, phrases.join('; ')].filter(Boolean).join(' ');
}

/**
 * What a text line shows under its head: who reads it, after the served
 * lead-in, then its diff; each only when the line has one.
 * @param {{ readers?: LineReader[] | null, diff?: TextDiff | null }} line
 * @param {string | undefined} readBy
 * @returns {HTMLElement[]}
 */
export function textLineParts(line, readBy) {
  /** @type {HTMLElement[]} */
  const parts = [];
  const readers = readersPhrase(line, readBy);
  if (readers) {
    const node = el('div', 'line sec readers');
    node.textContent = readers;
    parts.push(node);
  }
  if (hasDiff(line)) parts.push(renderDiff(/** @type {TextDiff} */ (line.diff)));
  return parts;
}

/**
 * Whether a line is a text change the diff draws, not a "was → now" value.
 * @param {{ diff?: TextDiff | null }} line
 * @returns {boolean}
 */
export function hasDiff(line) {
  return Boolean(line?.diff && Array.isArray(line.diff.lines));
}
