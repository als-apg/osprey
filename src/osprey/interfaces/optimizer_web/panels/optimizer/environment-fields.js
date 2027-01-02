// @ts-check
/**
 * The rows of an environment's form (environment-form.js): a knob, a
 * measurement, the goal, and what the service answered on each channel. A row
 * edits the form of environment-model.js in place. An answer refreshes the
 * lines under a channel and the range offered for it; the controls are rebuilt
 * only when a row comes or goes.
 *
 * Also the note at the top of a page.
 *
 * @module environment-fields
 */

import { attachChannelCombobox } from '/design-system/js/channel-combobox.js';
import { icon } from '/design-system/js/icons.js';
import { effectiveStep, limitsNode, unansweredLine } from './channel-limits.js';
import { isChannelRange, maxStepOf, measurementName, offerRange } from './environment-model.js';
import { banner, button, field, issueLine, seg } from './form-parts.js';
import { fmt, h, replaceChildren } from './hyperscript.js';
import { TARGETS } from './targets.js';
import { DIRECTIONS } from './words.js';

/**
 * @typedef {import('./environment-model.js').EnvironmentForm} EnvironmentForm
 * @typedef {import('./channel-limits.js').LimitsAnswer} LimitsAnswer
 * @typedef {import('./environment-model.js').KnobRow} KnobRow
 * @typedef {import('./environment-model.js').MeasurementRow} MeasurementRow
 *
 * What a page tells the next one: what was saved, what a copy leaves out.
 * @typedef {{ tone: 'ok'|'warn', text: string, lines: string[] }} Note
 *
 * What a channel reads, or why it did not answer. In its place: null while it
 * is asked, undefined when it was not.
 * @typedef {{ reading?: any, error?: string }} ReadAnswer
 *
 * What the rows need of the form they are in. `touch`: an entry changed;
 * `asked`: a channel name did; `rebuild`: draw the rows again.
 * @typedef {{
 *   form: () => EnvironmentForm,
 *   limits: (channel: string) => LimitsAnswer|null|undefined,
 *   read: (channel: string) => ReadAnswer|null|undefined,
 *   issuesAt: (field: string) => string[],
 *   suggestions: () => string[],
 *   touch: () => void,
 *   asked: () => void,
 *   rebuild: () => void,
 * }} RowsContext
 */

/** @type {[string, string][]} */
const REDUCTIONS = [
  ['', 'One channel'],
  ['rms', 'RMS'],
  ['mean', 'Mean'],
  ['max', 'Max'],
];

/** @param {Note|undefined} note */
export function noteNode(note) {
  if (!note) return null;
  const lines = note.lines.map((text) => h('div', { text }));
  return banner(note.tone, 'environment', h('b', { text: note.text }), ...lines);
}

/**
 * The lines under a knob's own largest change per write: the one of the channel
 * limits, and which of the two applies. While the limits' value is not known,
 * or the entry is no value, the rule alone.
 *
 * @param {KnobRow} knob
 * @param {import('./channel-limits.js').LimitsVerdict|undefined} verdict
 * @returns {string[]}
 */
function maxStepLines(knob, verdict) {
  const own = maxStepOf(knob);
  const known = verdict?.state === 'known' || verdict?.state === 'none';
  const limit = verdict?.largest_step ?? null;
  const lines = known ? [`In the channel limits: ${limit === null ? 'none' : fmt(limit)}.`] : [];
  if (!known || (own === null && knob.maxStep.trim())) {
    lines.push('The smaller of this value and the channel limits applies.');
  } else if (own === null && limit === null) {
    lines.push('One write may cross the whole range.');
  } else if (own === limit) {
    lines.push('The two are equal.');
  } else if (effectiveStep(own, verdict) === own) {
    lines.push('The environment’s value applies.');
  } else {
    lines.push('The channel limits’ value applies.');
  }
  return lines;
}

/** @param {RowsContext} context */
export function createRows({
  form,
  limits: limitsOf,
  read: readOf,
  issuesAt,
  suggestions,
  touch,
  asked,
  rebuild,
}) {
  /** @type {import('/design-system/js/channel-combobox.js').ChannelComboboxHandle[]} */
  let boxes = [];
  /** What each row refreshes in place. */
  /** @type {(() => void)[]} */
  let live = [];
  /** By row id, whether its fold is open, over a redraw. @type {Map<string, boolean>} */
  const folds = new Map();

  function refresh() {
    for (const update of live) update();
  }

  /** What the control system answered for `channel`; null for nothing to say. */
  function readNode(/** @type {string} */ channel) {
    const { target } = form();
    if (!channel.trim() || !target) return null;
    const quiet = (/** @type {string} */ text) => h('span', { class: 'opt-text opt-quiet', text });
    if (isChannelRange(channel)) return quiet('Several channels: they are read when you save.');
    const answer = readOf(channel);
    if (answer === undefined) return null;
    if (answer === null) return quiet('Waiting for its value.');
    const where = TARGETS[/** @type {keyof typeof TARGETS} */ (target)]?.label ?? target;
    if (answer.error) {
      return h(
        'span',
        { class: 'opt-flag', 'data-read': 'none' },
        icon('triangle-alert', { size: 12 }),
        `Did not answer on ${where}: ${answer.error}`
      );
    }
    const { value, units } = answer.reading;
    const shown = typeof value === 'number' ? fmt(value) : JSON.stringify(value);
    return h('span', {
      class: 'opt-text',
      'data-read': 'value',
      text: `Reads ${shown}${units ? ` ${units}` : ''} on ${where}.`,
    });
  }

  /**
   * A channel's input, with suggestions where the deployment lists its channels.
   *
   * @param {string} id
   * @param {string} label
   * @param {string} value
   * @param {(value: string) => void} onInput
   */
  function channelInput(id, label, value, onInput) {
    const input = /** @type {HTMLInputElement} */ (
      h('input', {
        class: 'osprey-field-input',
        id,
        type: 'text',
        'aria-label': label,
        autocomplete: 'off',
        spellcheck: 'false',
        value,
        oninput: () => {
          onInput(input.value);
          touch();
          refresh();
          asked();
        },
      })
    );
    const host = h('div', null, input);
    boxes.push(attachChannelCombobox(input, suggestions));
    return host;
  }

  /**
   * @param {string} id
   * @param {string} label
   * @param {string} value
   * @param {(value: string) => void} onInput
   * @param {Record<string, unknown>} [props]
   */
  function textInput(id, label, value, onInput, props = {}) {
    return /** @type {HTMLInputElement} */ (
      h('input', {
        class: 'osprey-field-input',
        id,
        type: 'text',
        'aria-label': label,
        autocomplete: 'off',
        ...props,
        value,
        oninput: (/** @type {Event} */ event) => {
          onInput(/** @type {HTMLInputElement} */ (event.target).value);
          touch();
        },
      })
    );
  }

  /**
   * A field with the reasons a save was refused for it.
   *
   * @param {string} label
   * @param {Node} control
   * @param {string} key
   * @param {{ raw?: string|null }} [options]
   */
  const fieldAt = (label, control, key, options = {}) =>
    field(label, control, { key, issues: issuesAt(key), ...options });

  /** Change the form, then draw its rows again. */
  const restructure = (/** @type {() => void} */ change) => () => {
    change();
    touch();
    rebuild();
  };

  /** @param {string} id  @param {string} label  @param {() => void} onclick */
  const removeButton = (id, label, onclick) =>
    h(
      'button',
      { type: 'button', class: 'osprey-icon-btn', id, 'aria-label': label, title: label, onclick },
      icon('trash')
    );

  /**
   * The largest change per write, in a fold: open for a value, until the
   * operator closes it, and always for a reason a save was refused.
   *
   * @param {KnobRow} knob
   */
  function maxStepFold(knob) {
    const { id } = knob;
    const key = `${id}:max_step`;
    const lines = h('div', { class: 'opt-env-status', 'aria-live': 'polite' });
    live.push(() => {
      const channel = knob.channel.trim();
      const verdict = channel ? limitsOf(channel)?.verdict : undefined;
      replaceChildren(
        lines,
        ...maxStepLines(knob, verdict).map((text) =>
          h('span', { class: 'opt-text opt-quiet', text })
        )
      );
    });
    const input = textInput(
      `opt-env-${id}-max_step`,
      'Largest change per write in the environment',
      knob.maxStep,
      (value) => {
        knob.maxStep = value;
        refresh();
      },
      { inputmode: 'decimal' }
    );
    const fold = /** @type {HTMLDetailsElement} */ (
      h(
        'details',
        {
          class: 'osprey-folder opt-sub-folder',
          open: issuesAt(key).length > 0 || (folds.get(id) ?? !!knob.maxStep.trim()),
        },
        h('summary', null, 'Largest change per write'),
        h(
          'div',
          { class: 'osprey-form-grid', style: '--cols: 1' },
          fieldAt('In the environment', input, key),
          lines
        )
      )
    );
    fold.addEventListener('toggle', () => folds.set(id, fold.open));
    return fold;
  }

  /** @param {KnobRow} knob */
  function knobNode(knob) {
    const { id } = knob;
    const status = h('div', { class: 'opt-env-status', 'aria-live': 'polite' });
    /** @type {['min'|'max'|'step', string][]} */
    const ends = [
      ['min', 'From'],
      ['max', 'To'],
      ['step', 'Step'],
    ];
    const inputs = ends.map(([key, label]) =>
      textInput(
        `opt-env-${id}-${key}`,
        `${label} of the range`,
        knob[key],
        (value) => {
          knob[key] = value;
          knob.offered = false;
        },
        { inputmode: 'decimal' }
      )
    );
    /** @param {Record<'min'|'max'|'step', number>|null} range */
    function offer(range) {
      ends.forEach(([key], i) => {
        knob[key] = range ? String(range[key]) : '';
        if (inputs[i].value !== knob[key]) inputs[i].value = knob[key];
      });
    }
    live.push(() => {
      const channel = knob.channel.trim();
      const limits = channel ? limitsOf(channel) : undefined;
      const read = channel ? readOf(channel) : undefined;
      /** @type {string|null} */
      let why = null;
      if (knob.offered) {
        // The limits bound the offer, so it waits for them.
        const offered =
          limits && read?.reading ? offerRange(read.reading.value, limits.verdict) : null;
        offer(offered?.range ?? null);
        why = offered?.why ?? null;
        knob.units = read?.reading?.units || '';
      }
      replaceChildren(
        status,
        limits?.verdict
          ? limitsNode(limits.verdict, effectiveStep(maxStepOf(knob), limits.verdict))
          : null,
        limits?.error ? unansweredLine(limits.error) : null,
        readNode(channel),
        why ? h('span', { class: 'opt-text opt-quiet', text: why }) : null
      );
    });
    const { key, readback } = knob;
    return h(
      'div',
      { class: 'opt-env-row', 'data-row': id },
      h(
        'div',
        { class: 'opt-env-line' },
        fieldAt(
          'Channel',
          channelInput(`opt-env-${id}-channel`, 'Channel of the knob', knob.channel, (value) => {
            knob.channel = value;
          }),
          `${id}:channel`,
          { raw: key === null ? null : `Knob ${key}` }
        ),
        removeButton(
          `opt-env-${id}-remove`,
          'Remove the knob',
          restructure(() => (form().knobs = form().knobs.filter((k) => k !== knob)))
        )
      ),
      status,
      readback === null
        ? null
        : fieldAt(
            'Readback channel',
            channelInput(`opt-env-${id}-readback`, 'Readback channel', readback, (value) => {
              knob.readback = value;
            }),
            `${id}:readback`
          ),
      h(
        'div',
        { class: 'osprey-form-grid', style: '--cols: 3' },
        ...ends.map(([end, label], i) => fieldAt(label, inputs[i], `${id}:${end}`))
      ),
      ...issuesAt(`${id}:range`).map(issueLine),
      maxStepFold(knob)
    );
  }

  /** @param {MeasurementRow} row */
  function measurementNode(row) {
    const { id } = row;
    const name = textInput(`opt-env-${id}-name`, 'Name of the measurement', row.name, (value) => {
      row.name = value;
      refresh();
    });
    live.push(() => (name.placeholder = measurementName(row)));
    const channels = row.channels.map((channel, i) => {
      const status = h('div', { class: 'opt-env-status', 'aria-live': 'polite' });
      live.push(() =>
        replaceChildren(
          status,
          row.channels[i].trim() ? limitsNode(null) : null,
          readNode(row.channels[i])
        )
      );
      const input = channelInput(
        `opt-env-${id}-channel-${i}`,
        'Channel of the measurement',
        channel,
        (value) => (row.channels[i] = value)
      );
      const drop = restructure(() => row.channels.splice(i, 1));
      return h(
        'div',
        { class: 'opt-env-channel' },
        h(
          'div',
          { class: 'opt-env-line' },
          input,
          row.channels.length > 1
            ? removeButton(`opt-env-${id}-drop-${i}`, 'Remove the channel', drop)
            : null
        ),
        status
      );
    });
    return h(
      'div',
      { class: 'opt-env-row', 'data-row': id },
      h(
        'div',
        { class: 'opt-env-line' },
        fieldAt('Name', name, `${id}:name`),
        removeButton(
          `opt-env-${id}-remove`,
          'Remove the measurement',
          restructure(() => (form().measurements = form().measurements.filter((m) => m !== row)))
        )
      ),
      fieldAt(
        'Reads',
        seg(
          `opt-env-${id}-reduce`,
          REDUCTIONS.map(([value, label]) => [value, label]),
          row.reduce,
          (value) =>
            restructure(() => (row.reduce = /** @type {MeasurementRow['reduce']} */ (value)))(),
          { label: 'How the channels are read' }
        ),
        `${id}:reduce`
      ),
      fieldAt(
        row.reduce ? 'Channels' : 'Channel',
        h('div', { class: 'opt-env-channels' }, ...channels),
        `${id}:channel`
      ),
      row.reduce
        ? button(
            `opt-env-${id}-add`,
            'Add channel',
            restructure(() => row.channels.push(''))
          )
        : null
    );
  }

  /** The goal: which measurement the runs optimize, and which way. */
  function goalNodes() {
    const goals = form().measurements.filter((m) => m.rest.selectable_as_objective !== false);
    const goal = goals.find((m) => m.id === form().goal);
    const pick = /** @type {HTMLSelectElement} */ (
      h(
        'select',
        {
          class: 'osprey-field-input',
          id: 'opt-env-goal',
          'aria-label': 'Goal',
          onchange: () => restructure(() => (form().goal = pick.value))(),
        },
        h('option', { value: '', text: 'Pick a measurement', disabled: true, selected: !goal }),
        ...goals.map((m) => {
          const option = h('option', { value: m.id, selected: m === goal });
          live.push(() => (option.textContent = measurementName(m) || 'Not named yet'));
          return option;
        })
      )
    );
    return [
      fieldAt('Measurement', pick, 'goal'),
      goal
        ? fieldAt(
            'Direction',
            seg(
              'opt-env-direction',
              Object.entries(DIRECTIONS).map(([value, { word }]) => [value, word]),
              goal.direction,
              (value) => {
                goal.direction = value;
                touch();
              },
              { label: 'Direction' }
            ),
            'direction'
          )
        : null,
    ];
  }

  return {
    knob: knobNode,
    measurement: measurementNode,
    goal: goalNodes,
    text: textInput,
    fieldAt,
    refresh,
    /** Drop what the drawn rows hold; before they are drawn again. */
    clear() {
      for (const box of boxes) box.destroy();
      boxes = [];
      live = [];
    },
  };
}
