// @ts-check
/**
 * The review screens (`review`, `review-changed`, `review-no-owner`): the
 * stored draft, and Start.
 *
 * The stage says what the run does to the machine, in plain words, then the
 * objective with its value now and each knob on the knob bar, over where it
 * has been in the last 30 days (draft-history.js). The inspector
 * holds the notices (a draft changed since it was shown, with the control
 * that acknowledges it; a session with no account; windows the service moved
 * on save; a refused Start; an environment that changed since), the summary of
 * the draft (draft-glance.js: one row per fact, each with its flags), the
 * limits of each knob a start writes on the draft's target (knob-limits.js),
 * the exact stored values by section in one folder, and in its foot how long
 * the service keeps the draft, what Start starts (the revision, the account,
 * the target), Edit draft and Start. The toolbar's primary slot holds the same
 * Start.
 *
 * Everything is drawn from the stored draft and the revision of the response
 * it came from, so what the operator reads is what Start runs. When Start is
 * enabled, what must be acknowledged and what is said beside Start come from
 * approval-model.js (`screen.gate`); both Starts start `screen.shown`, the job
 * and revision the view drew, and `actions.start` sends nothing if the store
 * has moved on since.
 *
 * Start keeps its place: the foot is pinned to the bottom of the inspector and
 * a notice that arrives late (the session's answer) grows the foot upward,
 * above Start, never under the cursor. Edit draft is always beside it, held
 * when it cannot open, so Start's width does not change either. Readings of
 * the machine are not part of the draft: a new reading redraws the stage
 * only, never Start. The folder of stored values is one element kept across
 * drawings: it stays open or closed as the operator left it, until another
 * draft is shown.
 *
 * The line on how long the draft is kept (draft-keep.js) follows the clock:
 * a timer rewrites that line alone when its words change, and reads nothing.
 * When the draft is no longer kept, the stage says so and offers to set it up
 * again from its values, and Start is held.
 *
 * @module review-view
 */

import { renderState } from '/design-system/js/panel-state.js';
import {
  REVIEWED_NOTICE,
  approvalEnvKey,
  environmentChanged,
  runEnvironmentId,
} from './approval-model.js';
import { MOVED_WINDOW, targetLabel } from './config-sections.js';
import { draftGlance, glanceFold } from './draft-glance.js';
import { draftHistory } from './draft-history.js';
import { DRAFT_GONE, KEEP_RULE, keepNow } from './draft-keep.js';
import { draftStage } from './draft-stage.js';
import { h, replaceChildren } from './hyperscript.js';
import { createLimitsReview, refusalReasons } from './knob-limits.js';
import { environmentLabelById } from './runs-list.js';
import { readingKey } from './store.js';

/**
 * @typedef {import('./store.js').State} State
 * @typedef {import('./store.js').Screen} Screen
 * @typedef {import('./approval-model.js').StartGate} StartGate
 */

/** A draft made from other content than the environment has now. */
const ENVIRONMENT_CHANGED =
  'The environment changed since this draft was made. The draft cannot be started. ' +
  'Open Edit draft, save it, and review it again.';

const NO_GATE = Object.freeze({ enabled: false, reason: null, warnings: [] });
/** @type {StartGate} */
const GONE_GATE = Object.freeze({ enabled: false, reason: DRAFT_GONE, warnings: [] });

/**
 * The draft's own read of its environment, when it is the one the draft names.
 *
 * @param {State} state
 */
function draftEnv(state) {
  const { approval, approvalEnv } = state;
  return approvalEnv.key && approvalEnv.key === approvalEnvKey(approval.config)
    ? approvalEnv
    : null;
}

/**
 * @param {string} tone  ok, warn or err
 * @param {string} kind  `data-notice`
 * @param {...(Node|string)} parts
 */
function notice(tone, kind, ...parts) {
  return h(
    'div',
    {
      class: `osprey-banner osprey-banner--${tone}`,
      'data-notice': kind,
      role: tone === 'err' ? 'alert' : 'status',
    },
    h('span', { class: 'osprey-banner-text' }, ...parts)
  );
}

/**
 * A refused start: what the service said, one reason per line.
 *
 * @param {string} text
 * @param {string[]} knobs  every knob of the environment
 */
function refusedNotice(text, knobs) {
  const reasons = refusalReasons(text, knobs);
  return notice(
    'err',
    'refused',
    h('b', { text: 'Not started. ' }),
    ...(reasons.length === 1 ? reasons : reasons.map((reason) => h('div', { text: reason })))
  );
}

/**
 * What Start starts, in one line: the revision, the account, the target.
 *
 * @param {State} state
 * @param {string|null} revision
 * @param {string} target
 */
function startsLine(state, revision, target) {
  const parts = [`Starts revision ${revision ? revision.slice(0, 8) : '(none)'} as shown`];
  if (state.ownerKnown === false) parts.push('with no account');
  else if (state.owner) parts.push(`as ${state.owner}`);
  return [
    `${parts.join(', ')}${target ? ', on the ' : '.'}`,
    target
      ? h('b', { class: target === 'live' ? 'opt-live' : null, text: targetLabel(target) })
      : null,
    target ? '.' : null,
  ];
}

/**
 * What Set it up again does, under a draft that is no longer kept.
 *
 * @param {import('./approval-model.js').OptimizationConfig|null} config
 */
function againNote(config) {
  return config
    ? 'Set it up again opens a new set-up with the values of this draft.'
    : 'Set it up again opens a new set-up.';
}

/** @type {import('./view-host.js').MountView} */
export function mountReviewView(ctx) {
  const { actions, shell } = ctx;
  const scroll = h('div', { class: 'opt-stage-scroll opt-draft-stage' });
  ctx.stage.replaceChildren(scroll);
  let stageKey = '';
  let inspectorKey = '';
  /** The readings the objective was last read with, so it is read again with them. */
  let objectiveFor = /** @type {unknown} */ (null);
  /**
   * How long the draft is kept: one node, moved into each new foot, so the
   * timer rewrites its words without drawing the inspector again.
   */
  const keepLine = h('p', { class: 'opt-keep', 'data-keep': '' });
  /** @type {ReturnType<typeof setTimeout>|undefined} */
  let keepTimer;
  /**
   * The state and screen last drawn, which the timer draws again.
   * @type {[State, Screen]|null}
   */
  let last = null;
  /** The folder of stored values, and the draft it was last drawn for. */
  const fold = glanceFold();
  let foldFor = /** @type {string|null} */ (null);
  /** The limits of the knobs: one element, so a late answer never rebuilds Start. */
  const limits = createLimitsReview(actions);

  /**
   * Start the draft shown. A start that did not happen may mean that the
   * environment changed, so the environments are read again.
   *
   * @param {{ jobId: string|null, revision: string|null }} shown
   */
  async function start(shown) {
    if (await actions.start(shown)) return;
    await actions.loadCatalog();
    void actions.refresh();
  }

  /** @param {import('./approval-model.js').OptimizationConfig|null} config */
  function setUpAgain(config) {
    if (config) actions.setUpFrom(config);
    else actions.newRun();
  }

  /**
   * @param {State} state
   * @param {Screen} screen
   * @param {boolean} gone  the draft is no longer kept
   */
  function drawStage(state, screen, gone) {
    const config = screen.config;
    const env = draftEnv(state);
    const where = [config?.environment_name || '', config?.control_target || ''];
    const observed = state.readings[readingKey('observables', where[0], where[1])];
    const moved = state.saveNote?.jobId === state.approval.jobId ? state.saveNote?.moved || [] : [];
    const past = draftHistory(state, config, env?.details);
    const key = JSON.stringify([
      gone,
      state.approval.jobId,
      state.approval.revision,
      !!env?.details,
      env?.models?.length,
      env?.readbacks,
      observed?.at,
      moved,
      Object.values(past.histories).map(Boolean),
      past.historyNote,
    ]);
    if (key === stageKey) return;
    stageKey = key;
    if (gone) {
      renderState(scroll, {
        icon: 'clock',
        message: 'This draft is no longer kept',
        detail: KEEP_RULE,
        action: { label: 'Set it up again', onClick: () => setUpAgain(config) },
      });
      return;
    }
    if (!config) {
      renderState(scroll, { loading: true, message: 'Reading the draft' });
      return;
    }
    /** @type {Record<string, import('./config-sections.js').Flag>} */
    const flags = Object.fromEntries(
      moved.map((name) => [name, { tone: 'warn', text: MOVED_WINDOW }])
    );
    replaceChildren(
      scroll,
      ...draftStage({
        config,
        env: env?.details || null,
        models: env?.models || null,
        values: env?.readbacks || {},
        objectiveNow: observed?.values?.[config.objective_name || ''],
        flags,
        histories: past.histories,
        historyNote: past.historyNote,
      })
    );
  }

  /**
   * @param {State} state
   * @param {Screen} screen
   * @param {StartGate} gate
   * @param {{ jobId: string|null, revision: string|null }} shown
   * @param {boolean} gone  the draft is no longer kept
   */
  function drawInspector(state, screen, gate, shown, gone) {
    const { approval, job } = state;
    const config = screen.config;
    const env = draftEnv(state);
    const note = state.saveNote?.jobId === approval.jobId ? state.saveNote : null;
    const label = environmentLabelById(state, runEnvironmentId(null, config), null) || null;
    const listError = state.environments.error;
    const key = JSON.stringify([
      gone,
      approval.jobId,
      approval.revision,
      approval.needsReview,
      approval.notice,
      gate,
      state.owner,
      state.ownerKnown,
      state.startError,
      note,
      job?.status,
      !!env?.details,
      env?.models?.length,
      env?.error,
      label,
      listError,
    ]);
    if (key === inspectorKey) return;
    inspectorKey = key;
    if (foldFor !== approval.jobId) {
      foldFor = approval.jobId;
      fold.open = false;
    }
    const reviewed = approval.notice === REVIEWED_NOTICE;
    // A draft that is gone has nothing to acknowledge and nothing to start:
    // the line on how long it is kept says so, above the held Start. Its
    // values go to the set-up (Set it up again), not here: the environment
    // they were read with is no longer read.
    const live = !gone;
    const options = { environmentLabel: label, moved: note?.moved || [] };
    const [glance, folder] =
      config && live
        ? draftGlance(config, env?.details || null, env?.models || null, options, fold)
        : [];
    const summary = config && [glance, limits.el, folder];
    const body = gone
      ? [h('p', { class: 'opt-note', 'data-gone': '', text: againNote(config) })]
      : [
          approval.notice
            ? notice(approval.needsReview ? 'warn' : 'ok', 'changed', approval.notice)
            : null,
          state.startError
            ? refusedNotice(state.startError, Object.keys(env?.details?.variables || {}))
            : null,
          environmentChanged(config, env?.details)
            ? notice('warn', 'environment-changed', ENVIRONMENT_CHANGED)
            : null,
          note ? notice(note.tone === 'ok' ? 'ok' : 'warn', 'saved', note.text) : null,
          env?.error
            ? notice('warn', 'environment', `The environment could not be read: ${env.error}`)
            : null,
          listError
            ? notice(
                'warn',
                'environments',
                `The environments could not be read again: ${listError}. ` +
                  'A change of the environment may not show here.'
              )
            : null,
          ...(summary || [h('p', { class: 'opt-note', text: 'Reading the draft' })]),
        ];
    const editable = !gone && job?.status === 'created';
    shell.fillInspector({
      title: 'Review and start',
      desc: live && approval.revision ? `revision ${approval.revision.slice(0, 8)}` : null,
      body,
      foot: h(
        'div',
        { class: 'opt-review-foot' },
        // Notices that arrive late sit here, above Start: the foot is pinned
        // to the bottom, so Start does not move.
        ...gate.warnings.map((text) => notice('warn', 'start-warning', text)),
        live && (approval.needsReview || reviewed)
          ? h(
              'label',
              { class: 'osprey-switch-label opt-ack' },
              h('input', {
                class: 'osprey-switch-input',
                type: 'checkbox',
                id: 'reviewed-check',
                checked: reviewed,
                disabled: reviewed,
                onchange: () => actions.markReviewed(),
              }),
              h('span', { class: 'osprey-switch' }),
              'I have looked at the new version'
            )
          : null,
        keepLine,
        live
          ? h(
              'p',
              { class: 'opt-foot-note' },
              ...startsLine(state, approval.revision, config?.control_target || '')
            )
          : null,
        gone || gate.enabled || !gate.reason
          ? null
          : h('p', { class: 'opt-foot-note opt-start-why', 'data-why': '', text: gate.reason }),
        h(
          'div',
          { class: 'opt-review-actions' },
          h(
            'button',
            {
              type: 'button',
              class: 'osprey-btn',
              id: 'edit-draft-btn',
              disabled: !editable,
              title: 'Edit draft',
              'data-tip-detail': editable
                ? 'Opens the set-up. A saved change needs a new look before Start.'
                : null,
              onclick: () => actions.editDraft(),
            },
            h('span', { class: 'osprey-btn-label', text: 'Edit draft' })
          ),
          h(
            'button',
            {
              type: 'button',
              class: 'osprey-btn primary opt-start',
              id: 'start-btn',
              disabled: !gate.enabled,
              title: gate.enabled ? 'Start run' : gate.reason || 'Start run',
              'data-tip-detail': gate.enabled
                ? 'Starts exactly the stored draft shown above.'
                : null,
              onclick: () => void start(shown),
            },
            h('span', { class: 'osprey-btn-label', text: 'Start run' })
          )
        )
      ),
    });
  }

  /** The timer's turn: draw again, unless the view has left the inspector. */
  function onKeepTimer() {
    if (keepLine.isConnected) paint();
  }

  /**
   * Draw the last state at the time now. Only what changed is drawn again:
   * between two reads of the service, only the line on how long the draft is
   * kept, until the draft is no longer kept.
   */
  function paint() {
    if (!last) return;
    const [state, screen] = last;
    const keep = keepNow(state, Date.now());
    const gone = keep.kind === 'gone';
    const gate = gone ? GONE_GATE : screen.gate || NO_GATE;
    const shown = screen.shown || { jobId: null, revision: null };
    drawStage(state, screen, gone);
    drawInspector(state, screen, gate, shown, gone);
    if (screen.config && !gone) {
      const env = draftEnv(state);
      limits.update({
        config: screen.config,
        env: env?.details || null,
        error: env?.error || null,
        revision: shown.revision,
        refusal: state.startError,
      });
    }
    keepLine.textContent = keep.text;
    keepLine.dataset.keep = keep.kind;
    keepLine.classList.toggle('is-warn', keep.warn);
    shell.setPrimary({
      label: 'Start run',
      id: 'toolbar-start-btn',
      disabled: !gate.enabled,
      why: gate.reason,
      detail: 'Starts exactly the stored draft shown in the inspector.',
      key: JSON.stringify(['start', shown, gate.enabled, gate.reason]),
      onClick: () => void start(shown),
    });
    clearTimeout(keepTimer);
    keepTimer = keep.next === null ? undefined : setTimeout(onKeepTimer, keep.next);
  }

  return {
    update(state, screen) {
      const config = screen.config;
      const env = draftEnv(state);
      // The objective's value now is read with each new reading of the knobs.
      if (
        config?.objective_name &&
        config.control_target &&
        env?.details &&
        objectiveFor !== env.readbacks
      ) {
        objectiveFor = env.readbacks;
        void actions.read('observables', config.environment_name || '', config.control_target, [
          config.objective_name,
        ]);
      }
      // Where the knobs have been, once the environment names their channels.
      draftHistory(state, config, env?.details, actions);
      last = [state, screen];
      paint();
    },
    unmount() {
      clearTimeout(keepTimer);
      limits.stop();
      last = null;
    },
  };
}
