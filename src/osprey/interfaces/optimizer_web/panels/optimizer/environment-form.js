// @ts-check
/**
 * The environments, in a dialog over any screen: their list
 * (environment-list.js), and the form here that makes or changes one
 * (its rows: environment-fields.js). The shell opens it while `state.opened`
 * is set, so a set-up behind it keeps its entries.
 *
 * The form asks for what each entered channel is limited to and what it reads,
 * on the control target picked in it. The two are asked apart: a channel that
 * does not answer takes long. An answer is kept by target and channel, so one
 * for another target or a name typed over is never shown. Neither holds a
 * save: the service decides, and each of its reasons shows at its field.
 *
 * @module environment-form
 */

import { debounce } from '/design-system/js/dom.js';
import { icon } from '/design-system/js/icons.js';
import { renderState } from '/design-system/js/panel-state.js';
import { askMissing, pickLimits, pickReading } from './channel-answers.js';
import { createRows, noteNode } from './environment-fields.js';
import { listPage } from './environment-list.js';
import {
  addKnob,
  addMeasurement,
  checkForm,
  contentOf,
  formOf,
  knobChannels,
  readChannels,
  refusalIssues,
} from './environment-model.js';
import { banner, button, issueLine, redraw, seg } from './form-parts.js';
import { h, replaceChildren } from './hyperscript.js';
import { TARGETS } from './targets.js';

/**
 * @typedef {import('./store.js').State} State
 * @typedef {import('./actions.js').Actions} Actions
 * @typedef {import('./environment-model.js').FieldIssue} FieldIssue
 * @typedef {import('./channel-limits.js').LimitsAnswer} LimitsAnswer
 * @typedef {import('./environment-fields.js').ReadAnswer} ReadAnswer
 * @typedef {import('./environment-fields.js').Note} Note
 *
 * One page of the dialog. `leave` says whether it may be left now; a form
 * with entries asks first.
 * @typedef {{ update: (state: State) => void, leave: () => boolean, end: () => void }} Page
 * @typedef {{
 *   body: HTMLElement,
 *   foot: HTMLElement,
 *   actions: Actions,
 *   title: (text: string) => void,
 *   close: () => void,
 *   list: (note?: Note) => void,
 *   form: (over: { id: string, name: string }|null, note?: Note) => void,
 * }} Frame
 */

/** How long a channel name rests before it is asked for. */
export const ASK_AFTER_MS = 400;

/**
 * The form of a new environment (`over` null) or of a stored one.
 *
 * @param {Frame} frame
 * @param {{ id: string, name: string }|null} over
 * @param {string} target  the control target to start with, '' for none
 * @param {Note} [note]
 * @returns {Page}
 */
function formPage(frame, over, target, note) {
  const { actions, body, foot } = frame;
  frame.title(over ? `Change ${over.name}` : 'New environment');
  let form = formOf(null, target);
  /** The revision the content was read with: a save over another one is refused. */
  /** @type {string|null} */
  let revision = null;
  /** @type {string|null} */
  let error = null;
  let ready = !over;
  let alive = true;
  let touched = false;
  let leaving = false;
  let saving = false;
  /** @type {FieldIssue[]} */
  let issues = [];
  /** @type {string[]} */
  let suggestions = [];
  /**
   * The answers on each channel, by `<target> <channel>`; null while asked.
   * @typedef {{ limits: Map<string, LimitsAnswer|null>,
   *   reads: Map<string, ReadAnswer|null> }} Answers
   */
  /** @returns {Answers} */
  const noAnswers = () => ({ limits: new Map(), reads: new Map() });
  let answers = noAnswers();
  const at = (/** @type {string} */ channel) => `${form.target} ${channel.trim()}`;

  /** Ask for the channels that have no answer yet on the target picked. */
  function ask() {
    if (!alive || !form.target) return;
    // "Check again" starts new maps, so what was asked before shows no more.
    const { target } = form;
    askMissing(answers.limits, knobChannels(form), {
      request: (names) => actions.channelStates(target, names),
      pick: pickLimits,
      onAnswer: refresh,
      key: at,
    });
    askMissing(answers.reads, readChannels(form), {
      request: (names) => actions.channelReadings(target, names),
      pick: pickReading,
      onAnswer: refresh,
      key: at,
    });
    refresh();
  }
  const rows = createRows({
    form: () => form,
    limits: (channel) => answers.limits.get(at(channel)),
    read: (channel) => answers.reads.get(at(channel)),
    issuesAt: (field) => issues.filter((i) => i.field === field).map((i) => i.text),
    suggestions: () => suggestions,
    touch,
    asked: debounce(ask, ASK_AFTER_MS),
    rebuild() {
      draw();
      ask();
    },
  });

  function refresh() {
    if (alive) rows.refresh();
  }

  /** The operator changed something: closing asks first from now on. */
  function touch() {
    touched = true;
    if (leaving) stay();
  }

  /** Draw the whole form: after a row came or went, and with a save's reasons. */
  function draw() {
    if (!alive) return;
    if (!ready) {
      renderState(
        body,
        error
          ? { icon: 'triangle-alert', message: 'The environment cannot be opened', detail: error }
          : { loading: true, message: 'Reading the environment' }
      );
      return drawFoot();
    }
    const active = /** @type {HTMLElement|null} */ (body.ownerDocument.activeElement);
    const focused = active && body.contains(active) ? active.id : '';
    rows.clear();
    const { fieldAt, text } = rows;
    const problems = (/** @type {string} */ key) =>
      issues.filter((i) => i.field === key).map((i) => issueLine(i.text));
    const section = (/** @type {string} */ title) =>
      h('h3', { class: 'osprey-section-label opt-flush', text: title });
    const { displayName } = form;
    replaceChildren(
      body,
      noteNode(note),
      error ? banner('warn', 'unusable', `Cannot be used now: ${error}`) : null,
      fieldAt(
        'Control target',
        seg(
          'opt-env-target',
          Object.entries(TARGETS).map(([id, t]) => [id, t.label, t.detail]),
          form.target,
          (value) => {
            form.target = value;
            refresh();
            ask();
          },
          { label: 'Control target' }
        ),
        'target',
        { raw: 'The channels are checked on it. The environment can be run on any target.' }
      ),
      h(
        'div',
        { class: 'opt-env-ask' },
        button('opt-env-check', 'Check the channels again', () => {
          answers = noAnswers();
          ask();
        })
      ),
      fieldAt(
        'Name',
        text('opt-env-name', 'Name', form.name, (value) => (form.name = value)),
        'name'
      ),
      displayName === null
        ? null
        : fieldAt(
            'Display name',
            text('opt-env-display', 'Display name', displayName, (value) => {
              form.displayName = value;
            }),
            'display_name'
          ),
      section('Knobs'),
      ...problems('knobs'),
      ...form.knobs.map(rows.knob),
      button('opt-env-add-knob', 'Add knob', () => add(addKnob)),
      section('Measurements'),
      ...problems('measurements'),
      ...form.measurements.map(rows.measurement),
      button('opt-env-add-measurement', 'Add measurement', () => add(addMeasurement)),
      section('Goal'),
      ...rows.goal()
    );
    refresh();
    if (focused) body.ownerDocument.getElementById(focused)?.focus();
    drawFoot();
  }

  /** @param {(form: import('./environment-model.js').EnvironmentForm) => { id: string }} make */
  function add(make) {
    const row = make(form);
    touch();
    draw();
    /** @type {HTMLElement|null} */ (body.querySelector(`[data-row="${row.id}"] input`))?.focus();
  }

  /** The foot: why the last save was refused, and Save, or whether to discard. */
  function drawFoot() {
    const loose = issues.filter((i) => i.field === null).map((i) => h('div', { text: i.text }));
    const placed = issues.length - loose.length;
    const marked = `${placed} problem${placed === 1 ? ' is' : 's are'} marked in the form.`;
    const refusal = issues.length
      ? banner(
          'err',
          'refused',
          h('b', { text: 'Not saved.' }),
          placed ? h('div', { text: marked }) : null,
          ...loose
        )
      : null;
    const row = leaving
      ? [
          h('span', { class: 'opt-text opt-grow', text: 'Discard what you entered?' }),
          button('opt-env-stay', 'Keep editing', stay),
          button('opt-env-discard', 'Discard', discard, { kind: 'danger' }),
        ]
      : [
          button('opt-env-cancel', 'Cancel', () => leave() && frame.list(), { disabled: saving }),
          ready
            ? button('opt-env-save', saving ? 'Saving' : 'Save', () => void save(), {
                kind: 'primary',
                disabled: saving,
              })
            : null,
        ];
    redraw(foot, refusal, h('div', { class: 'opt-dialog-foot' }, ...row));
  }

  function stay() {
    leaving = false;
    drawFoot();
  }

  function discard() {
    touched = false;
    frame.list();
  }

  function leave() {
    if (saving) return false;
    if (!touched) return true;
    leaving = true;
    drawFoot();
    document.getElementById('opt-env-stay')?.focus();
    return false;
  }

  async function save() {
    if (saving) return;
    issues = checkForm(form);
    if (issues.length) return draw();
    saving = true;
    drawFoot();
    const sent = over && { id: over.id, revision };
    const answer = await actions.saveEnvironment(contentOf(form), form.target, sent);
    if (!alive) return;
    saving = false;
    if (answer?.ok) {
      const silent = Object.entries(answer.data?.unanswered || {});
      return frame.list({
        tone: silent.length ? 'warn' : 'ok',
        text: `Saved “${form.name.trim()}”.`,
        lines: silent.map(([channel, reason]) => `${channel} did not answer: ${reason}`),
      });
    }
    issues = answer
      ? refusalIssues(form, answer)
      : [{ field: null, text: 'Another change is under way.' }];
    draw();
  }

  async function load() {
    if (!over) return;
    const answer = await actions.environmentContent(over.id);
    if (!alive) return;
    const { content = null, revision: read = null, error: fault = null } = answer.data || {};
    error = answer.ok ? fault : answer.error;
    if (answer.ok && content) {
      form = formOf(content, form.target);
      revision = read;
      ready = true;
    } else {
      error ||= 'the service sent no content';
    }
    draw();
    ask();
  }

  void actions.channelList().then((list) => (suggestions = list));
  draw();
  void load();
  return {
    update() {},
    leave,
    end() {
      alive = false;
      rows.clear();
    },
  };
}

/**
 * The dialog of the environments. `update` opens, fills and closes it as the
 * store says.
 *
 * @param {{ actions: Actions, doc?: Document }} options
 */
export function createEnvironments({ actions, doc = document }) {
  /** @type {HTMLDialogElement|null} */
  let dialog = null;
  /** @type {Page|null} */
  let page = null;
  /** @type {State|null} */
  let latest = null;
  /** The control target of the screen behind, which a form starts with. */
  let target = '';
  let shown = 0;
  /** @type {HTMLElement|null} */
  let opener = null;

  /** @param {() => Page} make */
  function show(make) {
    page?.end();
    page = make();
    if (latest) page.update(latest);
  }

  function close() {
    if (page && !page.leave()) return;
    actions.closeEnvironments();
  }

  function open() {
    opener = /** @type {HTMLElement|null} */ (doc.activeElement);
    const title = h('h2', { class: 'opt-dialog-title opt-grow', id: 'opt-env-title' });
    const body = h('div', { class: 'opt-su-body opt-env-body' });
    const foot = h('div', { class: 'opt-env-foot' });
    dialog = /** @type {HTMLDialogElement} */ (
      h(
        'dialog',
        {
          class: 'opt-dialog opt-env-dialog',
          'aria-labelledby': 'opt-env-title',
          'data-dialog': 'environments',
        },
        h(
          'header',
          { class: 'opt-env-head' },
          title,
          h(
            'button',
            {
              type: 'button',
              class: 'osprey-icon-btn',
              id: 'opt-env-x',
              'aria-label': 'Close the environments',
              onclick: close,
            },
            icon('x')
          )
        ),
        body,
        foot
      )
    );
    // Escape: the browser asks the dialog to cancel; a keydown is heard too.
    dialog.addEventListener('cancel', (event) => {
      event.preventDefault();
      close();
    });
    dialog.addEventListener('keydown', (event) => {
      if (event.key !== 'Escape') return;
      event.preventDefault();
      close();
    });
    /** @type {Frame} */
    const frame = {
      body,
      foot,
      actions,
      title: (text) => (title.textContent = text),
      close,
      list: (note) => show(() => listPage(frame, note)),
      form: (over, note) => show(() => formPage(frame, over, target, note)),
    };
    doc.body.append(dialog);
    dialog.showModal();
    if (latest?.opened?.at === 'new') frame.form(null);
    else frame.list();
  }

  function shut() {
    page?.end();
    page = null;
    if (dialog?.open) dialog.close();
    dialog?.remove();
    dialog = null;
    if (opener?.isConnected) opener.focus();
  }

  return {
    /**
     * @param {State} state
     * @param {string|null} behind  the control target of the screen
     */
    update(state, behind) {
      latest = state;
      target = behind || '';
      const id = state.opened?.id ?? 0;
      if (id === shown) return page?.update(state);
      shown = id;
      if (dialog) shut();
      if (id) open();
    },
  };
}
