// @ts-check
/**
 * The part of a knob's range that a knob bar shows: the part that matters,
 * made large when it is a small part of the range.
 *
 * What matters on a bar is its search window, each value it marks and the
 * extent of the knob's history. When that spans less than a quarter of the
 * track's range ({@link ZOOM_BELOW}), the track shows that part with a margin
 * on each side ({@link ZOOM_MARGIN}), at least a twentieth of the range wide
 * ({@link ZOOM_NARROWEST}), inside the range, with its ends on round numbers.
 * Otherwise, and when a zoom would not at least double the scale
 * ({@link ZOOM_GAIN}), the track is the whole range.
 *
 * A view whose values move while it is watched keeps what it showed
 * ({@link createZoomMemory}): the shown range stays while what matters stays
 * clear of its cut ends ({@link ZOOM_EDGE}), widens when something comes
 * nearer, and does not narrow while the life (a run, a set-up) is the same.
 *
 * @module knob-zoom
 */

/**
 * Zoom when what matters spans less than this share of the range. A quarter
 * of a 400 px track is 100 px and 12 of the 48 history bars: that reads as it
 * is, and the whole range gives the context.
 */
export const ZOOM_BELOW = 0.25;

/**
 * The margin on each side of what matters, as a share of its width: it takes
 * the middle two thirds of the track, no mark sits on an end, and a value
 * that moves a little stays inside.
 */
export const ZOOM_MARGIN = 0.25;

/**
 * The narrowest range shown, as a share of the whole: one value, or values
 * that coincide, still get a width. A zoom is at most 20 times; more shows
 * the noise of a reading as a distance.
 */
export const ZOOM_NARROWEST = 1 / 20;

/** A zoom that does not at least double the scale shows the whole range. */
export const ZOOM_GAIN = 2;

/**
 * What matters stays this share of the shown width away from a cut end, or
 * the kept range widens: a mark never sits on the break at that end. At an
 * end that is a limit of the range, a value can be at the end.
 */
export const ZOOM_EDGE = 0.05;

/**
 * @typedef {{ lo: number, hi: number }} Range
 *
 * A view's memory of what it showed: the range to show on the whole range
 * (`track`) for the extent of what matters now (`part`, from
 * {@link interestOf}).
 * @typedef {(track: Range, part: Range|null) => Range} KeepRange
 *
 * What matters on a bar: its search window (drawn only when both ends are
 * numbers and in order), the values it marks, and its history's extent.
 * @typedef {{
 *   window?: { min: number|null|undefined, max: number|null|undefined }|null,
 *   values?: (number|null|undefined)[],
 *   history?: { min: number, max: number }|null,
 * }} ZoomParts
 */

/**
 * @param {unknown} v
 * @returns {v is number}
 */
const isNumber = (v) => typeof v === 'number' && Number.isFinite(v);

/**
 * A number without the noise of floating-point steps; -0 is 0.
 *
 * @param {number} v
 */
const clean = (v) => Number(v.toPrecision(12)) || 0;

/** Room for the noise of a division, so a round end stays where it is. */
const NOISE = 1e-9;

/**
 * The extent of what matters, inside the range; null when nothing is given.
 *
 * @param {Range} track
 * @param {ZoomParts} parts
 * @returns {Range|null}
 */
export function interestOf(track, { window = null, values = [], history = null }) {
  const points = values.filter(isNumber);
  if (window && isNumber(window.min) && isNumber(window.max) && window.min <= window.max) {
    points.push(window.min, window.max);
  }
  if (history && isNumber(history.min) && isNumber(history.max)) {
    points.push(history.min, history.max);
  }
  if (!points.length) return null;
  const inside = (/** @type {number} */ v) => Math.min(track.hi, Math.max(track.lo, v));
  return { lo: inside(Math.min(...points)), hi: inside(Math.max(...points)) };
}

/**
 * The round step at or above `size`: 1, 2 or 5 times a power of ten.
 *
 * @param {number} size  > 0
 */
export function roundStep(size) {
  const power = 10 ** Math.floor(Math.log10(size));
  const m = size / power;
  return clean((m <= 1 + NOISE ? 1 : m <= 2 + NOISE ? 2 : m <= 5 + NOISE ? 5 : 10) * power);
}

/**
 * `range` cut to the track; the whole track when the zoom would not at least
 * double the scale.
 *
 * @param {Range} track
 * @param {Range} range
 * @returns {Range}
 */
function fit(track, range) {
  const lo = Math.max(track.lo, range.lo);
  const hi = Math.min(track.hi, range.hi);
  return (hi - lo) * ZOOM_GAIN > track.hi - track.lo ? { lo: track.lo, hi: track.hi } : { lo, hi };
}

/**
 * The range the track shows for the extent of what matters (the rule of
 * this module). The whole track when that is a quarter of it or more, or
 * when nothing is given.
 *
 * @param {Range} track  the whole range: the safe range, or a run's search window
 * @param {Range|null} part  from {@link interestOf}
 * @returns {Range}
 */
export function shownRange(track, part) {
  const size = track.hi - track.lo;
  if (!(size > 0) || !part || part.hi - part.lo >= size * ZOOM_BELOW) {
    return { lo: track.lo, hi: track.hi };
  }
  const width = Math.max((part.hi - part.lo) * (1 + 2 * ZOOM_MARGIN), size * ZOOM_NARROWEST);
  // Inside the range: moved away from a limit rather than cut by it.
  const lo = Math.min(Math.max((part.lo + part.hi - width) / 2, track.lo), track.hi - width);
  const step = roundStep(width / 10);
  return fit(track, {
    lo: clean(Math.floor(lo / step + NOISE) * step),
    hi: clean(Math.ceil((lo + width) / step - NOISE) * step),
  });
}

/**
 * The range the track shows for a bar's window, values and history.
 *
 * @param {Range} track
 * @param {ZoomParts} parts
 * @returns {Range}
 */
export const zoomRange = (track, parts) => shownRange(track, interestOf(track, parts));

/**
 * Both ranges in one: the range a view showed, widened to cover a new one.
 *
 * @param {Range} track
 * @param {Range} a
 * @param {Range} b
 * @returns {Range}
 */
export function widenRange(track, a, b) {
  return fit(track, { lo: Math.min(a.lo, b.lo), hi: Math.max(a.hi, b.hi) });
}

/**
 * Whether what matters lies inside `shown`, clear of each end that cuts the
 * range ({@link ZOOM_EDGE}).
 *
 * @param {Range} track
 * @param {Range} shown
 * @param {Range|null} part
 */
function holds(track, shown, part) {
  if (!part) return true;
  const edge = (shown.hi - shown.lo) * ZOOM_EDGE;
  const lo = shown.lo > track.lo ? shown.lo + edge : shown.lo;
  const hi = shown.hi < track.hi ? shown.hi - edge : shown.hi;
  return part.lo >= lo && part.hi <= hi;
}

/**
 * What a view showed, by knob, for one life (a run, a set-up). A knob's range
 * stays while what matters lies inside it, clear of its cut ends; when
 * something leaves that, it widens to cover the rule's range too; it never
 * narrows. A new life forgets every range; so does another whole range for
 * the same knob.
 */
export function createZoomMemory() {
  let life = '';
  /** @type {Map<string, Range>} */
  const kept = new Map();
  return {
    /** The life the ranges are kept for. */
    get life() {
      return life;
    },
    /**
     * Keep the ranges for `next`: a life that is not the one kept starts with none.
     *
     * @param {string} next
     */
    begin(next) {
      if (next === life) return;
      life = next;
      kept.clear();
    },
    /**
     * The memory of one knob's bar, to give the bar as `zoom.keep`.
     *
     * @param {string} name
     * @returns {KeepRange}
     */
    keeper(name) {
      return (track, part) => {
        const key = `${name}|${track.lo}|${track.hi}`;
        const before = kept.get(key);
        /** @type {Range} */
        let range;
        if (!before) range = shownRange(track, part);
        else if (holds(track, before, part)) range = before;
        else range = widenRange(track, before, shownRange(track, part));
        kept.set(key, range);
        return range;
      };
    },
  };
}

/** @typedef {ReturnType<typeof createZoomMemory>} ZoomMemory */
