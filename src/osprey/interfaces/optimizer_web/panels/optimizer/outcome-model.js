// @ts-check
/**
 * How a run ended and what it left on the machine, as pure data, for the
 * outcome of the present job and for a past run.
 *
 * Every sentence follows from a field the service sends; where the fields do
 * not tell, the sentence says that it is not known:
 *
 * - A completed run ends with its `on_complete` (from its stored config):
 *   `apply_best` writes the best feasible point (the stored run's
 *   `best_point` when the service stored one), `restore` writes the starting
 *   setpoints back, `hold` leaves the last point tried. A completed run with
 *   no config read names no end action.
 * - A cancelled or failed run writes nothing after the stop: the machine
 *   holds the last setpoints written, and nothing restores by itself. The stop
 *   can land inside an evaluation after one of its writes, so the last evaluation
 *   recorded is not claimed as the point on the machine. A failed run whose
 *   end action is `restore` may have failed in that write: what it left is
 *   not known.
 * - A run that stopped inside a move of several writes has a report of it
 *   (`interrupted_move` of the job, or of the stored run once the service no
 *   longer holds the job). The report then says where the knobs were left,
 *   whatever the status and the end action.
 * - A readonly run, and a run whose write request ended before anyone
 *   approved it, wrote nothing.
 * - A stored run whose job the service no longer holds has no status: how it
 *   ended, and so what it left, is not known. A job that has not ended is
 *   under way, never a past run.
 *
 * @module outcome-model
 */

import { authorizationNote } from './approval-model.js';
import { isActive } from './poller.js';
import {
  STOP_WORDS,
  authorizationEnd,
  endedWord,
  endingOf,
  knobSentences,
  stoppedMove,
} from './words.js';

/**
 * @typedef {import('./run-model.js').RunFigures} RunFigures
 * @typedef {import('./approval-model.js').OptimizationConfig} OptimizationConfig
 * @typedef {'completed'|'failed'|'cancelled'|'open'|'unknown'} OutcomeKind
 * @typedef {'ok'|'warn'|'err'|'info'} Tone
 * @typedef {import('./objective-chart.js').EndTone} EndTone
 * @typedef {import('./words.js').MoveReport} MoveReport
 * @typedef {Record<string, import('./approval-model.js').VariableMetadata>} KnobMeta
 *
 * What the machine holds after the run. `values` are the knob values the
 * fields prove are on the machine; null when they do not, which is always
 * the case for a stopped run (a stop inside a later evaluation may have
 * overtaken its last record). `unapplied` is the evaluation (from 1) of the
 * best point a cancelled `apply_best` run did not get to write.
 * @typedef {{
 *   tone: Tone,
 *   text: string,
 *   written: boolean|null,
 *   values: Record<string, number>|null,
 *   unapplied: number|null,
 * }} MachineState
 *
 * `knobsLeft` has a sentence per knob for a run that stopped inside a move,
 * else none.
 * @typedef {{
 *   kind: OutcomeKind,
 *   status: string|null,
 *   word: string,
 *   tone: Tone,
 *   lead: string,
 *   machine: MachineState,
 *   knobsLeft: string[],
 *   reasons: string[],
 *   end: { index: number, label: string, tone: EndTone }|null,
 * }} Outcome
 */

/**
 * @param {string|null|undefined} status
 * @returns {OutcomeKind}
 */
function outcomeKind(status) {
  if (!status) return 'unknown';
  return endingOf(status)?.kind ?? 'open';
}

/**
 * The run's word for its outcome: "Completed", "Failed at 11", "Cancelled at 29".
 *
 * @param {string|null} status
 * @param {number} done
 * @returns {string}
 */
function outcomeWord(status, done) {
  const ending = endingOf(status);
  if (ending) return endedWord(ending, done);
  return status ? String(status) : 'Status unknown';
}

/**
 * Whether the run's write request ended before anyone approved it: the
 * service records `ended` with reason `released`, or a person declined it
 * (words.js `authorizationEnd`). Nothing was written.
 *
 * @param {any} auth  the job's `write_authorization`
 * @returns {boolean}
 */
function neverApproved(auth) {
  if (auth?.state === 'ended' && auth.reason === 'released') return true;
  return authorizationEnd(auth)?.kind === 'declined';
}

/**
 * The knob values of `record` for the config's variables; null when it has none.
 *
 * @param {Record<string, unknown>|null|undefined} record
 * @param {string[]} names
 * @returns {Record<string, number>|null}
 */
export function pointOf(record, names) {
  if (!record) return null;
  /** @type {Record<string, number>} */
  const out = {};
  for (const name of names) {
    const v = record[name];
    if (typeof v === 'number' && Number.isFinite(v)) out[name] = v;
  }
  return Object.keys(out).length ? out : null;
}

/**
 * Whether two points name the same value for every knob of `names`.
 *
 * @param {Record<string, number>|null} a
 * @param {Record<string, number>|null} b
 * @param {string[]} names
 */
function samePoint(a, b, names) {
  return !!a && !!b && names.every((n) => a[n] === b[n]);
}

/**
 * The report of the move a run stopped in: of its job, or of the stored run
 * when the service no longer holds the job. Null when there is none.
 *
 * @param {any} job
 * @param {any} [details]  the stored run's `HistoricalRunDetails`
 * @returns {MoveReport|null}
 */
export function interruptedMove(job, details = null) {
  return job?.interrupted_move ?? details?.interrupted_move ?? null;
}

/**
 * What the run left on the machine.
 *
 * `applied` is the point a completed `apply_best` run wrote when the service
 * stored it (`best_point` of a stored run); without it the best feasible
 * evaluation of the figures stands for it.
 *
 * @param {{
 *   kind: OutcomeKind,
 *   config: OptimizationConfig|null,
 *   figures: RunFigures|null,
 *   auth?: any,
 *   variables: string[],
 *   applied?: Record<string, unknown>|null,
 *   report?: MoveReport|null,
 * }} source  `report`: see {@link interruptedMove}
 * @returns {MachineState}
 */
export function leftOnMachine({
  kind,
  config,
  figures,
  auth = null,
  variables,
  applied = null,
  report = null,
}) {
  const done = figures?.done ?? 0;
  const onComplete = config?.on_complete;
  /** @type {(tone: Tone, text: string, written: boolean|null, values?: Record<string, number>|null, unapplied?: number|null) => MachineState} */
  const state = (tone, text, written, values = null, unapplied = null) => ({
    tone,
    text,
    written,
    values,
    unapplied,
  });
  /** @param {number|null} evaluation */
  const notApplied = (evaluation) =>
    evaluation ? ` The best point (evaluation ${evaluation}) was not applied.` : '';
  const wantedBest = kind === 'cancelled' && onComplete === 'apply_best';
  const best = figures?.bestIndex;
  if (kind === 'open') return state('info', 'The run has not ended.', null);
  const move = stoppedMove(report);
  if (report && move) {
    const lost = kind === 'unknown' ? 'The service no longer holds the status of this run. ' : '';
    // Knobs that stand between two points do not stand at the best one. Any
    // other stop can have been at the end of the move that applied it.
    const between = report.known && report.between_points && !report.knobs.some((k) => k.uncertain);
    const unapplied = wantedBest && between && best != null ? best + 1 : null;
    const wrote = done > 0 || report.knobs.some((k) => k.last_written !== null);
    return state(
      'warn',
      `${lost}${move.lines.join(' ')}${notApplied(unapplied)}`,
      report.known && wrote ? true : null,
      null,
      unapplied
    );
  }
  if (kind === 'unknown') {
    return state(
      'info',
      'The service no longer holds the status of this run, so how it ended and what it left on the machine are not known.',
      null
    );
  }
  if (config?.execution_mode === 'readonly') {
    return state('info', 'Nothing was written: the run could only read the machine.', false);
  }
  if (neverApproved(auth)) {
    return state(
      'info',
      'Nothing was written: the run ended before its writes were approved.',
      false
    );
  }
  if (kind === 'completed') {
    switch (onComplete) {
      case 'apply_best': {
        const found = pointOf(figures?.bestRecord, variables);
        const stored = pointOf(applied, variables);
        const point = stored || found;
        // The evaluation is named only when the figures' best is the point written.
        const at =
          figures?.bestIndex != null && (!stored || samePoint(stored, found, variables))
            ? ` (evaluation ${figures.bestIndex + 1})`
            : '';
        return state('ok', `The best point${at} was applied at the end.`, true, point);
      }
      case 'restore':
        return state(
          'ok',
          'The starting setpoints were written back at the end.',
          true,
          pointOf(figures?.initial, variables)
        );
      case 'hold':
        return state(
          'ok',
          `The machine holds the last point tried${done ? ` (evaluation ${done})` : ''}.`,
          true,
          pointOf(figures?.lastRecord, variables)
        );
      default:
        return state(
          'info',
          'The run completed. Its settings were not read, so its end action is not known.',
          true
        );
    }
  }
  // A failed run whose end action writes the starting setpoints back may have
  // failed in that write: some, all or none of them were written.
  if (kind === 'failed' && onComplete === 'restore') {
    return state(
      'warn',
      'What the machine holds is not known: if the run failed while it wrote the starting setpoints back, some, all or none of them were written. Check the machine.',
      null
    );
  }
  // Cancelled or failed: no write follows the stop. The stop can land inside
  // an evaluation after one of its writes, so no recorded point is claimed.
  if (!done) {
    return state(
      'warn',
      'No evaluation was recorded. Nothing was restored: any knob the run wrote keeps its value.',
      null
    );
  }
  // Only an end action that would have applied the best point leaves it unapplied.
  const unapplied = wantedBest && best != null && best !== done - 1 ? best + 1 : null;
  return state('warn', `${STOP_WORDS.after}${notApplied(unapplied)}`, true, null, unapplied);
}

/**
 * The reasons the service gave for the end: the job's error, and a write
 * authorization that ended with a reason. An approval a person declined or
 * withdrew, or one that expired, is the one reason, in plain words
 * (words.js `authorizationEnd`).
 *
 * @param {any} job
 * @returns {string[]}
 */
export function endReasons(job) {
  const end = authorizationEnd(job?.write_authorization);
  if (end) return [end.reason];
  /** @type {string[]} */
  const reasons = [];
  const error = typeof job?.error_message === 'string' ? job.error_message.trim() : '';
  if (error) reasons.push(error);
  const auth = job?.write_authorization;
  if (auth?.state === 'ended') {
    const note = authorizationNote(auth)?.text;
    const detail = typeof auth.detail === 'string' ? auth.detail.trim() : '';
    const text = [note, detail].filter(Boolean).join(' ');
    if (text && !reasons.includes(text)) reasons.push(text);
  }
  return reasons;
}

/**
 * The lead of a failed run. One whose approval a person declined was never
 * approved; one whose approval was withdrawn or expired was stopped. Any
 * other failure keeps its words.
 *
 * @param {any} auth  the job's `write_authorization`
 * @param {number} done  the evaluations recorded
 * @returns {string}
 */
function failedLead(auth, done) {
  const end = authorizationEnd(auth);
  if (end?.kind === 'declined') return 'Not approved.';
  if (done) return `Stopped at evaluation ${done}.`;
  return end ? 'Stopped before any evaluation was recorded.' : 'Failed.';
}

/**
 * The status chip's words for a failed or cancelled run: why it stopped, and
 * what it left. A run that stopped inside a move says where, one fact per
 * line; one that wrote nothing (readonly, or ended before its writes were
 * approved) says so; only a run that may have written is told that the
 * machine keeps the last setpoints written.
 *
 * @param {{ kind: 'failed'|'cancelled', config: OptimizationConfig|null,
 *   figures: RunFigures|null, auth: any, report?: MoveReport|null }} source
 *   `auth`: the job's `write_authorization`; `report`: see {@link interruptedMove}
 * @returns {string}
 */
export function stopText({ kind, config, figures, auth, report = null }) {
  const end = authorizationEnd(auth);
  let lead = 'The run was cancelled.';
  if (kind === 'failed')
    lead = end ? `The run ended. ${end.reason}` : 'The run stopped with an error.';
  const move = stoppedMove(report);
  if (move) return [lead, ...move.lines].join('\n');
  const machine = leftOnMachine({ kind, config, figures, auth, variables: [] });
  return `${lead} ${machine.written === false ? 'Nothing was written.' : STOP_WORDS.after}`;
}

/**
 * How the run ended, in words: the lead of the banner, what the machine
 * holds, the reasons and the chart's end mark.
 *
 * @param {{
 *   status: string|null,
 *   job: any,
 *   config: OptimizationConfig|null,
 *   figures: RunFigures|null,
 *   applied?: Record<string, unknown>|null,
 *   details?: any,
 *   knobMeta?: KnobMeta|null,
 * }} source  `applied`: the stored run's `best_point`, when there is one;
 *   `details`: the stored run, once read; `knobMeta`: the environment's knobs
 * @returns {Outcome}
 */
export function outcomeOf({
  status,
  job,
  config,
  figures,
  applied = null,
  details = null,
  knobMeta = null,
}) {
  const kind = outcomeKind(status);
  const done = figures?.done ?? 0;
  const variables = config?.variables || job?.variable_names || [];
  const report = interruptedMove(job, details);
  const move = stoppedMove(report, knobMeta);
  const machine = leftOnMachine({
    kind,
    config,
    figures,
    auth: job?.write_authorization,
    variables,
    applied,
    report,
  });
  /** @type {Record<OutcomeKind, string>} */
  const leads = {
    completed: 'Completed.',
    failed: failedLead(job?.write_authorization, done),
    cancelled: done ? `Cancelled at evaluation ${done}.` : 'Cancelled.',
    open: isActive(status) ? `This run is under way (${status}).` : `This job is ${status}.`,
    unknown: 'Status unknown.',
  };
  const ending = endingOf(status);
  /** @type {Record<string, { label: string, tone: EndTone }>} */
  const marks = {
    failed: { label: 'stopped', tone: 'error' },
    cancelled: { label: 'cancelled', tone: 'warning' },
  };
  const mark = marks[kind];
  let tone = ending ? ending.tone : machine.tone;
  if (kind === 'completed' && machine.tone !== 'ok') tone = 'info';
  return {
    kind,
    status,
    word: outcomeWord(status, done),
    tone,
    lead: leads[kind],
    machine,
    knobsLeft: move ? knobSentences(move) : [],
    reasons: kind === 'failed' || kind === 'cancelled' ? endReasons(job) : [],
    end: mark && done ? { index: done - 1, ...mark } : null,
  };
}

/**
 * The banner's sentences: the lead, the service's reasons, the machine.
 *
 * @param {import('./outcome-inspector.js').Source} source
 * @param {Outcome} outcome
 * @returns {{ lead: string, text: string }}
 */
export function bannerText(source, outcome) {
  const when = source.started ? `${source.started.day} ${source.started.clock}` : null;
  let lead = outcome.lead;
  if (source.stored && when) lead = `Run of ${when}.${source.status ? ` ${outcome.lead}` : ''}`;
  if (outcome.kind === 'open') {
    return {
      lead,
      text: isActive(source.status)
        ? 'Its run page shows its evaluations and its controls.'
        : 'It is not the job of now: its evaluations and its controls are not shown here.',
    };
  }
  const reasons = outcome.reasons.map((r) => (/[.!?]$/.test(r) ? r : `${r}.`));
  return { lead, text: [...reasons, outcome.machine.text].join(' ') };
}

/**
 * The change of each knob from before the run to the values on the machine,
 * in the config's order; knobs with no value on either side are left out.
 *
 * @param {string[]} names
 * @param {Record<string, number>|null} before
 * @param {Record<string, number>|null} after
 * @returns {{ name: string, from: number, to: number, delta: number }[]}
 */
export function knobChanges(names, before, after) {
  if (!before || !after) return [];
  return names
    .filter((n) => typeof before[n] === 'number' && typeof after[n] === 'number')
    .map((name) => ({
      name,
      from: before[name],
      to: after[name],
      delta: after[name] - before[name],
    }));
}
