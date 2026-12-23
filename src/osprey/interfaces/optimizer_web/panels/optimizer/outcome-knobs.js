// @ts-check
/**
 * The knobs of an ended run: the Knobs view of the outcome's chart area and
 * the inspector's list of what changed on the machine.
 *
 * Each knob is drawn on its safe range (`VariableMetadata.min_value`/
 * `max_value`), or on its search window when the environment has not been
 * read, over where the knob has been (knob-history.js), with three marks:
 * where it started (`initial_point`/`snapshots.initial`), its best
 * evaluation, and its final value, the value it holds after the run when the
 * outcome proves one (see outcome-model.js: the best point an `apply_best`
 * run applied, the start a `restore` run wrote back, the last point a `hold`
 * run tried). Marks of one value are one mark, named by each. When the
 * window, the marks and the history lie in a small part of the range, the
 * bar shows that part (knob-zoom.js). A line under the bar says when the
 * best lies outside the values of the knob's history. Under the rows, each
 * knob at each evaluation as a line in its search window. A value the run
 * does not hold is not drawn.
 *
 * @module outcome-knobs
 */

import { fmt, h } from './hyperscript.js';
import { KNOB_KEYS, knobBar, knobLabel, knobLegend, knobName, markGroups } from './knob-bar.js';
import { HISTORY_DAYS, historyKey, historyText } from './knob-history.js';
import { signed } from './words.js';

/**
 * @typedef {import('./approval-model.js').OptimizationConfig} OptimizationConfig
 * @typedef {import('./approval-model.js').EnvironmentDetails} EnvironmentDetails
 * @typedef {import('./run-model.js').RunFigures} RunFigures
 * @typedef {import('./outcome-model.js').MachineState} MachineState
 */

const SVG_NS = 'http://www.w3.org/2000/svg';

/**
 * @param {string} tag
 * @param {Record<string, string|number>} attrs
 * @returns {SVGElement}
 */
function svg(tag, attrs) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, String(value));
  return node;
}

/** @param {string|undefined} units */
const unit = (units) => (units ? `\u00a0${units}` : '');

/**
 * A knob's search window: the one the run used (`variable_bounds` of its job,
 * clamped and snapped by the service), else the stored config's; null
 * without one.
 *
 * @param {Record<string, number[]>|null|undefined} bounds
 * @param {OptimizationConfig|null} config
 * @param {string} name
 * @returns {{ min: number, max: number }|null}
 */
function windowOf(bounds, config, name) {
  const used = bounds?.[name];
  if (Array.isArray(used) && Number.isFinite(used[0]) && Number.isFinite(used[1])) {
    return { min: used[0], max: used[1] };
  }
  const o = config?.variable_overrides?.[name];
  return typeof o?.min === 'number' && typeof o?.max === 'number'
    ? { min: o.min, max: o.max }
    : null;
}

/**
 * @param {Record<string, unknown>|null|undefined} record
 * @param {string} name
 * @returns {number|null}
 */
function valueOf(record, name) {
  const v = record?.[name];
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

/**
 * @typedef {{
 *   variables: string[],
 *   config: OptimizationConfig|null,
 *   bounds?: Record<string, number[]>|null,
 *   env: EnvironmentDetails|null,
 *   figures: RunFigures,
 *   machine: MachineState,
 *   records: Record<string, unknown>[],
 *   histories?: Record<string, import('./knob-history.js').Histogram|null>,
 * }} KnobsSource
 */

/**
 * Where the run's knobs have been, as far as the panel holds it: the
 * setpoint channel of each knob (what `GET knob-history` is asked for), each
 * knob's histogram by its name, and how many knobs have one.
 *
 * @param {import('./store.js').State} state
 * @param {string|null|undefined} target  the run's control target
 * @param {string[]} variables
 * @param {EnvironmentDetails|null} env
 */
export function knobHistories(state, target, variables, env) {
  const channels = variables.map(
    (name) => /** @type {any} */ (env?.variables?.[name])?.setpoint_pv || name
  );
  /** @type {Record<string, import('./knob-history.js').Histogram|null>} */
  const byName = {};
  variables.forEach((name, i) => {
    byName[name] = state.knobHistory[historyKey(target || '', channels[i])]?.histogram ?? null;
  });
  return { channels, byName, count: Object.values(byName).filter(Boolean).length };
}

/** The words beside an ended run's bar for each of its marks. */
const MARK_WORDS = Object.freeze({ start: 'start', best: 'best', current: 'now', final: 'final' });

/** The line under a bar whose best lies outside the knob's history. */
const OUTSIDE_HISTORY = `Best is outside the values of the last ${HISTORY_DAYS} days`;

/**
 * Words as a list: "a", "a and b", "a, b and c".
 *
 * @param {string[]} words
 */
const listed = (words) =>
  words.length > 1 ? `${words.slice(0, -1).join(', ')} and ${words[words.length - 1]}` : words[0];

/**
 * Whether `value` lies outside the values of a knob's history; false without
 * a history or a value. The slack keeps an archive's rounding of the same
 * setpoint inside.
 *
 * @param {import('./knob-history.js').Histogram|null} histogram
 * @param {number|null} value
 */
function outsideHistory(histogram, value) {
  if (!histogram || value === null) return false;
  const { min, max } = histogram;
  const slack = 1e-6 * Math.max(Math.abs(min), Math.abs(max));
  return value < min - slack || value > max + slack;
}

/**
 * The words of an ended run's bar: the knob, its marks ("Started 0.12 A,
 * best 0.48 A, final 0.48 A") and its history.
 *
 * @param {string} title
 * @param {{ start: number|null, best: number|null, final: number|null }} marks
 * @param {string} units
 * @param {import('./knob-history.js').Histogram|null} history
 */
function barLabel(title, { start, best, final }, units, history) {
  /** @type {[string, number|null][]} */
  const named = [
    ['started', start],
    ['best', best],
    ['final', final],
  ];
  const said = named
    .filter(([, v]) => v !== null)
    .map(([word, v]) => `${word} ${fmt(v)}${unit(units)}`)
    .join(', ');
  return [title, said && `${said[0].toUpperCase()}${said.slice(1)}`, historyText(history, units)]
    .filter(Boolean)
    .join('. ');
}

/**
 * The knob rows of the Knobs view.
 *
 * @param {KnobsSource} source
 * @returns {HTMLElement}
 */
function knobRows({ variables, config, bounds, env, figures, machine, histories }) {
  const onMachine = machine.values;
  const endWord = onMachine ? 'final' : 'last';
  return h(
    'div',
    { class: 'opt-out-knobs' },
    h(
      'div',
      { class: 'opt-out-knob head' },
      h('span', { class: 'osprey-kicker', text: 'Knob' }),
      h('span', {
        class: 'osprey-kicker',
        text: env ? 'Safe range and search window' : 'Search window',
      }),
      h('span', { class: 'osprey-kicker opt-out-right', text: `Start · best · ${endWord}` })
    ),
    ...variables.map((name) => {
      const meta = env?.variables?.[name] || null;
      const win = windowOf(bounds, config, name);
      const lo = meta ? meta.min_value : win?.min;
      const hi = meta ? meta.max_value : win?.max;
      const start = valueOf(figures.initial, name);
      const best = valueOf(figures.bestRecord, name);
      const final = onMachine ? valueOf(onMachine, name) : null;
      // Without a final value the last evaluation recorded is named, not drawn:
      // it is not proof of what the knob holds.
      const last = final === null ? valueOf(figures.lastRecord, name) : null;
      const units = meta?.units || '';
      const history = histories?.[name] ?? null;
      return h(
        'div',
        { class: 'opt-out-knob', 'data-knob': name },
        knobName(name, meta),
        typeof lo === 'number' && typeof hi === 'number'
          ? h(
              'div',
              null,
              knobBar({
                lo,
                hi,
                window: meta ? win : null,
                marks: { start, best, final },
                merge: true,
                units,
                zoom: { history, of: meta ? KNOB_KEYS.track : KNOB_KEYS.window },
                historyNote: historyText(history, units),
                label: barLabel(
                  knobLabel(name, meta).title,
                  { start, best, final },
                  units,
                  history
                ),
              }),
              outsideHistory(history, best)
                ? h('p', { class: 'opt-kbar-note', text: OUTSIDE_HISTORY })
                : null
            )
          : h('span'),
        h(
          'div',
          { class: 'opt-out-knob-vals' },
          ...markGroups({ start, best, final }).map(({ kinds, value }) =>
            h(
              'span',
              { class: `opt-kbar-val${kinds.includes('final') ? ' opt-out-strong' : ''}` },
              ...kinds.map((kind) => h('i', { class: `opt-swatch opt-swatch-${kind}` })),
              `${listed(kinds.map((kind) => MARK_WORDS[kind]))} ${fmt(value)}${unit(units)}`
            )
          ),
          last === null ? null : h('span', { text: `last ${fmt(last)}${unit(units)}` })
        )
      );
    })
  );
}

/**
 * Each knob at each evaluation: a line in its search window (the band), the
 * start dashed, the best evaluation a vertical line. A knob with neither a
 * window nor a value read gets the band alone.
 *
 * @param {KnobsSource} source
 * @returns {HTMLElement|null}
 */
function traces({ variables, config, bounds, env, figures, records }) {
  const n = Math.max(records.length, figures.total ?? 0);
  if (records.length < 2) return null;
  const W = 100;
  const H = 24;
  const rows = variables.map((name) => {
    const values = records.map((r) => valueOf(r, name));
    const seen = /** @type {number[]} */ (values.filter((v) => v !== null));
    const range =
      windowOf(bounds, config, name) ||
      (seen.length ? { min: Math.min(...seen), max: Math.max(...seen) } : null);
    const lo = range?.min ?? 0;
    const span = range ? range.max - range.min || 1 : 1;
    const y = (/** @type {number} */ v) => Math.max(0, Math.min(H, H - ((v - lo) / span) * H));
    const x = (/** @type {number} */ i) => ((i + 0.5) / n) * W;
    const points = values
      .map((v, i) => (v === null ? null : `${x(i).toFixed(2)},${y(v).toFixed(2)}`))
      .filter(Boolean);
    const box = svg('svg', {
      class: 'opt-out-spark',
      viewBox: `0 0 ${W} ${H}`,
      preserveAspectRatio: 'none',
      'aria-hidden': 'true',
    });
    box.append(svg('rect', { class: 'opt-out-spark-band', x: 0, y: 0, width: W, height: H }));
    const start = range ? valueOf(figures.initial, name) : null;
    if (start !== null) {
      box.append(
        svg('line', { class: 'opt-out-spark-start', x1: 0, x2: W, y1: y(start), y2: y(start) })
      );
    }
    if (figures.bestIndex !== null) {
      const bx = x(figures.bestIndex);
      box.append(svg('line', { class: 'opt-out-spark-best', x1: bx, x2: bx, y1: 0, y2: H }));
    }
    if (points.length > 1)
      box.append(svg('path', { class: 'opt-out-spark-line', d: `M${points.join('L')}` }));
    const meta = env?.variables?.[name] || null;
    const { title } = knobLabel(name, meta);
    const last = valueOf(figures.lastRecord, name);
    return h(
      'div',
      { class: 'opt-out-trace' },
      h('span', { class: 'opt-out-trace-name', title: name, text: title }),
      box,
      h('span', {
        class: 'opt-out-trace-val',
        text: last === null ? '' : `${fmt(last)}${unit(meta?.units)}`,
      })
    );
  });
  return h(
    'div',
    { class: 'opt-out-traces' },
    h(
      'div',
      { class: 'osprey-section-label opt-flush' },
      'Knobs at each evaluation',
      h('span', {
        class: 'osprey-aside',
        text: 'band = search window, dashed = start, line = best',
      })
    ),
    ...rows
  );
}

/**
 * The Knobs view: the rows and, under them, the knobs at each evaluation.
 *
 * @param {KnobsSource} source
 * @returns {HTMLElement}
 */
export function knobsView(source) {
  if (!source.variables.length) {
    return h('p', { class: 'opt-note', text: 'This run names no knob.' });
  }
  return h('div', { class: 'opt-out-scroll' }, knobRows(source), traces(source));
}

/**
 * The key to the Knobs view's drawings.
 *
 * @param {MachineState} machine
 * @param {boolean} withSafeRange
 * @param {boolean} [withHistory]  a knob has a history drawn
 * @returns {HTMLElement}
 */
export function knobsKey(machine, withSafeRange, withHistory = false) {
  /** @type {import('./knob-bar.js').KnobKey[]} */
  const keys = withSafeRange ? ['track', 'window', 'start', 'best'] : ['start', 'best'];
  if (machine.values) keys.push('final');
  if (withHistory) keys.push('history');
  // An ended run's best is its best, not the best so far.
  return knobLegend(keys, { best: 'best' });
}

/**
 * Rows of "before → after" per knob, with the change.
 *
 * @param {{ name: string, from: number, to: number, delta: number }[]} changes
 * @param {EnvironmentDetails|null} env
 * @returns {HTMLElement}
 */
export function changeRows(changes, env) {
  return h(
    'div',
    { class: 'opt-out-changes' },
    ...changes.map((c) => {
      const meta = env?.variables?.[c.name] || null;
      const { title, channel } = knobLabel(c.name, meta);
      return h(
        'div',
        {
          class: 'opt-out-change',
          'data-knob': c.name,
          'data-from': String(c.from),
          'data-to': String(c.to),
        },
        h('span', { class: 'opt-out-change-label', title, text: title }),
        h('span', {
          class: 'opt-out-change-range',
          text: `${fmt(c.from)} → ${fmt(c.to)}${unit(meta?.units)}`,
        }),
        h('span', { class: 'opt-out-change-raw', title: channel || '', text: channel || '' }),
        h('span', { class: 'opt-out-change-delta', text: signed(c.delta) })
      );
    })
  );
}
