// @ts-check
/**
 * The knob bar: one drawing of a knob's range, the same in every view.
 *
 * The track is a range (the safe range of a knob in set-up and review, the
 * search window on the run page). On it, each optional: the search window (a
 * band), the value before the run (a line), and the marks of a run: where it
 * started (a tick), the best point so far (a ring), the last point it wrote
 * (a dot), and the value an ended run left (a dot). A value the caller does
 * not have is not drawn: the bar never places a mark it was not given. A view
 * that asks for it (`merge`) draws marks of one value as one mark that shows
 * each of their shapes.
 *
 * A view that asks for it (`zoom`) gets a track that shows the part of the
 * range where its window, its marks and its history lie, when that part is
 * small (knob-zoom.js). Then the end labels are the values the track shows,
 * a break crosses each end that cuts the range, a line under the bar names
 * the whole range, and so does its text alternative. A limit of the range
 * inside the part shown is the track's own end, where it is.
 *
 * A knob is named by its `VariableMetadata.description`, with the channel
 * identifier on a second line; a knob with no description is named by its
 * identifier alone ({@link knobLabel}).
 *
 * @module knob-bar
 */

import { fmt, h } from './hyperscript.js';
import { HISTORY_DAYS, historyBars } from './knob-history.js';
import { interestOf, shownRange } from './knob-zoom.js';

/** The key to the bar's drawings, in the operator's words. */
export const KNOB_KEYS = Object.freeze({
  track: 'safe range',
  window: 'search window',
  now: 'now',
  start: 'start',
  best: 'best so far',
  current: 'on the machine',
  final: 'final',
  recorded: 'last evaluation recorded',
  history: `setpoint, last ${HISTORY_DAYS} days`,
});

/**
 * @typedef {keyof typeof KNOB_KEYS} KnobKey
 * @typedef {{ start?: number|null, best?: number|null, current?: number|null, final?: number|null }} KnobMarks
 * @typedef {typeof MARK_KINDS[number]} MarkKind
 * @typedef {{
 *   lo: number,
 *   hi: number,
 *   window?: { min: number|null|undefined, max: number|null|undefined }|null,
 *   now?: number|null,
 *   marks?: KnobMarks,
 *   tone?: 'problem'|'clamped'|null,
 *   units?: string,
 *   label?: string,
 *   ends?: boolean,
 *   history?: number[]|null,
 *   historyNote?: string,
 *   merge?: boolean,
 *   zoom?: KnobZoom|null,
 * }} KnobBarSpec
 *
 * The zoom of a bar: `history` is the knob's histogram, put onto the bars of
 * the range shown (it replaces the spec's `history`); `keep` is the view's
 * memory of the range it showed (knob-zoom.js); `of` names the whole range
 * in the words (default: the safe range).
 * @typedef {{
 *   history?: import('./knob-history.js').Histogram|null,
 *   keep?: import('./knob-zoom.js').KeepRange|null,
 *   of?: string,
 * }} KnobZoom
 */

/** The marks of a run, in the order they are drawn: a later one lies on top. */
const MARK_KINDS = /** @type {const} */ (['start', 'best', 'current', 'final']);

/**
 * The marks of a run by value: marks of one value make one group, in the
 * order they are drawn; a mark with no value is in none.
 *
 * @param {KnobMarks} marks
 * @returns {{ kinds: MarkKind[], value: number }[]}
 */
export function markGroups(marks) {
  /** @type {{ kinds: MarkKind[], value: number }[]} */
  const groups = [];
  for (const kind of MARK_KINDS) {
    const value = marks[kind];
    if (typeof value !== 'number' || !Number.isFinite(value)) continue;
    const same = groups.find((g) => g.value === value);
    if (same) same.kinds.push(kind);
    else groups.push({ kinds: [kind], value });
  }
  return groups;
}

/**
 * Where `value` sits on the track `[lo, hi]`, in percent of its width,
 * clamped to the track; the middle for an empty track; null for no value.
 *
 * @param {number|null|undefined} value
 * @param {number} lo
 * @param {number} hi
 * @returns {number|null}
 */
export function position(value, lo, hi) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return null;
  if (!(hi > lo)) return 50;
  return Math.max(0, Math.min(100, ((value - lo) / (hi - lo)) * 100));
}

/**
 * The two lines that name a knob: its description, then its identifier; the
 * identifier alone when it has no description.
 *
 * @param {string} name  the variable's identifier (the channel)
 * @param {{ description?: string|null }|null|undefined} meta  its `VariableMetadata`
 * @returns {{ title: string, channel: string|null }}
 */
export function knobLabel(name, meta) {
  const description = (meta?.description || '').trim();
  return description ? { title: description, channel: name } : { title: name, channel: null };
}

/**
 * The knob's name as two lines (see {@link knobLabel}).
 *
 * @param {string} name
 * @param {{ description?: string|null }|null|undefined} meta
 * @returns {HTMLElement}
 */
export function knobName(name, meta) {
  const { title, channel } = knobLabel(name, meta);
  return h(
    'span',
    { class: 'opt-knob-name' },
    h('span', { class: 'opt-knob-title', title, text: title }),
    channel ? h('span', { class: 'opt-knob-channel', title: channel, text: channel }) : null
  );
}

/**
 * @param {string} cls
 * @param {number|null} at
 * @param {string} kind
 */
function mark(cls, at, kind) {
  return at === null
    ? null
    : h('div', { class: cls, 'data-mark': kind, style: `left: ${at.toFixed(2)}%` });
}

/**
 * One mark for the marks of one value: each of their shapes, centred on the
 * one point, named by every kind in `data-mark`.
 *
 * @param {MarkKind[]} kinds
 * @param {number|null} at
 */
function merged(kinds, at) {
  if (kinds.length === 1) return mark(`opt-kbar-mark opt-kbar-${kinds[0]}`, at, kinds[0]);
  return at === null
    ? null
    : h(
        'div',
        {
          class: 'opt-kbar-mark opt-kbar-merged',
          'data-mark': kinds.join(' '),
          style: `left: ${at.toFixed(2)}%`,
        },
        ...kinds.map((kind) => h('i', { class: `opt-kbar-${kind}` }))
      );
}

/**
 * A knob bar.
 *
 * @param {KnobBarSpec} spec
 * @returns {HTMLElement}
 */
export function knobBar({
  lo,
  hi,
  window = null,
  now = null,
  marks = {},
  tone = null,
  units = '',
  label = '',
  ends = true,
  history = null,
  historyNote = '',
  merge = false,
  zoom = null,
}) {
  const shown = zoom ? zoomedRange({ lo, hi, window, now, marks }, zoom) : { lo, hi };
  const cut = `${shown.lo > lo ? ' is-cut-lo' : ''}${shown.hi < hi ? ' is-cut-hi' : ''}`;
  const at = (/** @type {number|null|undefined} */ v) => position(v, shown.lo, shown.hi);
  const track = h('div', { class: `opt-kbar-track${cut}` });
  const from = at(window?.min);
  const to = at(window?.max);
  if (from !== null && to !== null && to >= from) {
    track.append(
      h('div', {
        class: `opt-kbar-window${tone ? ` is-${tone}` : ''}`,
        'data-mark': 'window',
        style: `left: ${from.toFixed(2)}%; width: ${Math.max(0.8, to - from).toFixed(2)}%`,
      })
    );
  }
  const drawn = merge
    ? markGroups(marks).map(({ kinds, value }) => merged(kinds, at(value)))
    : MARK_KINDS.map((kind) => mark(`opt-kbar-mark opt-kbar-${kind}`, at(marks[kind]), kind));
  for (const node of [mark('opt-kbar-now', at(now), 'now'), ...drawn]) {
    if (node) track.append(node);
  }
  const unit = units ? `\u00a0${units}` : '';
  const heights = zoom ? historyBars(zoom.history, shown.lo, shown.hi) : history;
  const words = cut
    ? `Shown ${fmt(shown.lo)} to ${fmt(shown.hi)}${unit} of the ${zoom?.of || KNOB_KEYS.track} ${fmt(lo)} to ${fmt(hi)}${unit}`
    : '';
  return h(
    'div',
    {
      class: cut ? 'opt-kbar is-zoomed' : 'opt-kbar',
      role: 'img',
      'aria-label': [label, words].filter(Boolean).join('. ') || null,
    },
    heights
      ? h(
          'div',
          {
            class: 'opt-kbar-hist',
            'data-mark': 'history',
            'data-tip': 'Where this knob has been',
            'data-tip-detail': historyNote || null,
            'data-tip-place': 'above',
          },
          // A place the knob was at all stays visible beside one it rarely left.
          ...heights.map((v) =>
            h('i', { style: `height: ${(v > 0 ? Math.max(v * 100, 8) : 0).toFixed(1)}%` })
          )
        )
      : null,
    track,
    ends
      ? h(
          'div',
          { class: 'opt-kbar-ends' },
          h('span', { text: fmt(shown.lo) }),
          h('span', { text: `${fmt(shown.hi)}${unit}` })
        )
      : null,
    words ? h('p', { class: 'opt-kbar-zoom', 'data-zoom': '', text: words }) : null
  );
}

/**
 * The range a zoomed bar shows: the rule of knob-zoom.js over its window, the
 * values it marks and its history, or the view's memory of what it showed.
 *
 * @param {Required<Pick<KnobBarSpec, 'lo'|'hi'|'window'|'now'|'marks'>>} spec
 * @param {KnobZoom} zoom
 */
function zoomedRange({ lo, hi, window, now, marks }, zoom) {
  const track = { lo, hi };
  const values = [now, ...MARK_KINDS.map((kind) => marks[kind])];
  const part = interestOf(track, { window, values, history: zoom.history });
  return zoom.keep ? zoom.keep(track, part) : shownRange(track, part);
}

/**
 * Move the marks of a drawn bar in place (a run's marks move every
 * evaluation; the bar is not rebuilt).
 *
 * @param {HTMLElement} bar  a {@link knobBar}
 * @param {KnobBarSpec} spec  the same track as the bar was drawn with
 */
export function updateKnobBar(bar, spec) {
  const fresh = knobBar(spec);
  const track = bar.querySelector('.opt-kbar-track');
  const next = fresh.querySelector('.opt-kbar-track');
  if (track && next) {
    track.replaceChildren(...next.childNodes);
    track.className = next.className;
  }
  const hist = bar.querySelector('.opt-kbar-hist');
  const nextHist = fresh.querySelector('.opt-kbar-hist');
  if (hist && nextHist) hist.replaceWith(nextHist);
  else if (nextHist) bar.prepend(nextHist);
  else hist?.remove();
  // The end labels and the line under a zoomed bar follow the range it shows.
  const below = (/** @type {Element|null} */ el) => {
    const nodes = [];
    for (let n = el?.nextElementSibling; n; n = n.nextElementSibling) nodes.push(n);
    return nodes;
  };
  const was = below(track);
  const now = below(next);
  if (track && was.map((n) => n.outerHTML).join('') !== now.map((n) => n.outerHTML).join('')) {
    for (const n of was) n.remove();
    track.after(...now);
  }
  bar.className = fresh.className;
  bar.setAttribute('aria-label', fresh.getAttribute('aria-label') ?? '');
}

/**
 * The key to the drawings a view uses.
 *
 * @param {KnobKey[]} keys
 * @param {Partial<Record<KnobKey, string>>} [words]  a view's own word for a drawing
 * @returns {HTMLElement}
 */
export function knobLegend(keys, words = {}) {
  return h(
    'span',
    { class: 'opt-legend' },
    ...keys.map((key) =>
      h(
        'span',
        { class: 'opt-legend-item', 'data-key': key },
        h('i', { class: `opt-swatch opt-swatch-${key}` }),
        words[key] ?? KNOB_KEYS[key]
      )
    )
  );
}
