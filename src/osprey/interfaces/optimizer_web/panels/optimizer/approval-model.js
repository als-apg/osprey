// @ts-check
/**
 * What the operator approves by clicking Start, as pure data.
 *
 * Everything here is computed from the STORED draft (`GET jobs/{id}/config`)
 * and the revision header of that same response — never from the form's local
 * state — because that stored draft is exactly what a start runs. The field review
 * of PR 2399 found these fields are bounded by no other layer, so the panel
 * is the one place a person sees them before the machine moves.
 *
 * The start gate is a small reducer: the revision Start sends is the one that
 * rendered the approval surface; a different revision, or a different draft
 * replacing one already on screen, re-renders the surface and holds Start
 * until the operator has looked again. It also warns, without holding, when
 * the session names no account (`relay/session`). A single-user deployment
 * names its operator here (the sidecar's single-user alias), so this is the
 * fallback for what that cannot cover: a roster deployment reached from a host
 * `osprey web`, a sidecar published off loopback, a build with no usable
 * account name. An owner-less start falls
 * back to the service's own account, unless the service is bound to a
 * control-context tree (then it is refused `owner_unknown`); even the
 * fallback is refused when a `login_tiers` map exists that does not list that
 * account. Either refusal comes before any write.
 *
 * @module approval-model
 */

import { authorizationEnd } from './words.js';

/**
 * Algorithms whose xopt generator is a `BayesianGenerator` (the service's
 * `_resolve_n_initial` branches on that class; BAxUS subclasses it).
 */
const BAYESIAN_ALGORITHMS = Object.freeze([
  'upper_confidence_bound',
  'expected_improvement',
  'baxus',
]);

/** Every `AlgorithmType` the service accepts, in its declaration order. */
export const ALGORITHMS = Object.freeze([
  'random',
  'latin_hypercube',
  'upper_confidence_bound',
  'expected_improvement',
  'baxus',
  'neldermead',
  'extremum_seeking',
  'rcds',
  'nsga2',
  'cnsga',
]);

/** `ObservableMetadata.direction`'s default when an observable sets none. */
export const DEFAULT_OBSERVABLE_DIRECTION = 'MAXIMIZE';

/**
 * @typedef {{ min?: number|null, max?: number|null, step_size?: number|null }} VariableOverride
 * @typedef {{ type: string, value: number }} ConstraintSpec
 * `environment_id`, `environment_revision`: the environment and its content the
 * service made the draft from. `held_variables`: the setpoint of each knob the
 * draft's model holds. `max_steps`, `writes`: the largest change per write of
 * each knob the run writes (null for none) and the most writes it makes, both
 * set by the service when it stores the draft; a config stored before the
 * service recorded them has neither.
 * @typedef {{
 *   environment_name?: string|null,
 *   environment_id?: string|null,
 *   environment_revision?: string|null,
 *   held_variables?: Record<string, number>|null,
 *   max_steps?: Record<string, number|null>|null,
 *   writes?: number|null,
 *   control_target?: string|null,
 *   execution_mode?: string|null,
 *   preset?: string|null,
 *   on_complete?: string,
 *   objective_name?: string|null,
 *   objective_direction?: string|null,
 *   algorithm?: string,
 *   n_iterations?: number,
 *   n_initial_samples?: number|null,
 *   variables?: string[]|null,
 *   variable_overrides?: Record<string, VariableOverride>|null,
 *   surrogate_model?: string,
 *   model_file?: string|null,
 *   algorithm_params?: Record<string, unknown>|null,
 *   constraints?: Record<string, ConstraintSpec>,
 *   environment_config?: Record<string, unknown>|null,
 * }} OptimizationConfig
 * @typedef {{
 *   min_value: number, max_value: number, units?: string, description?: string,
 *   step_size?: number, max_step?: number|null, setpoint_pv?: string,
 * }} VariableMetadata
 * @typedef {{ kind?: string, display_name?: string, units?: string, direction?: string }} ObservableMetadata
 * @typedef {{
 *   name: string,
 *   id?: string|null,
 *   revision?: string|null,
 *   variables: Record<string, VariableMetadata>,
 *   observables: Record<string, ObservableMetadata>,
 *   default_objective?: string,
 *   available_objectives?: string[],
 * }} EnvironmentDetails
 * @typedef {{ label: string, path: string, variables?: string[]|null }} ModelFileInfo
 */

/**
 * The initial-sample count a start will use, mirroring the service's
 * `OptimizationConfig.initial_evaluations`: an explicit value (at least 1) wins, except that a
 * Bayesian run on a pre-trained model defaults to 1; a null count on a
 * Bayesian run is max(2, n_vars + 1); every other algorithm defaults to 1.
 *
 * @param {OptimizationConfig} config
 * @returns {{ count: number|null, derived: boolean, rule: string }}
 */
export function initialSamples(config) {
  const explicit = config.n_initial_samples;
  const bayesian = BAYESIAN_ALGORITHMS.includes(config.algorithm || '');
  if (bayesian && config.model_file) {
    if (explicit != null) return { count: explicit, derived: false, rule: 'set in the draft' };
    return { count: 1, derived: true, rule: 'pre-trained model: 1' };
  }
  if (explicit != null) {
    return { count: Math.max(1, explicit), derived: false, rule: 'set in the draft' };
  }
  if (bayesian) {
    const nVars = config.variables?.length;
    if (nVars == null) return { count: null, derived: true, rule: 'max(2, variables + 1)' };
    return { count: Math.max(2, nVars + 1), derived: true, rule: `max(2, ${nVars} + 1)` };
  }
  return { count: 1, derived: true, rule: 'the current machine state' };
}

/**
 * The objective's direction, and whether the draft overrides the observable's
 * own default (the case the operator must notice: it inverts "better").
 *
 * @param {OptimizationConfig} config
 * @param {EnvironmentDetails|null} env
 * @returns {{ effective: string|null, observableDefault: string|null, mismatch: boolean, overridden: boolean }}
 */
export function objectiveDirection(config, env) {
  const name = config.objective_name;
  const observable = name && env ? env.observables?.[name] : undefined;
  const observableDefault = observable
    ? observable.direction || DEFAULT_OBSERVABLE_DIRECTION
    : null;
  const explicit = config.objective_direction || null;
  return {
    effective: explicit || observableDefault,
    observableDefault,
    overridden: explicit !== null,
    mismatch: explicit !== null && observableDefault !== null && explicit !== observableDefault,
  };
}

/**
 * The channels a pre-trained surrogate holds fixed: its trained variables that
 * the draft does not tune (the service fixes them at their current values).
 *
 * @param {OptimizationConfig} config
 * @param {ModelFileInfo[]|null} models
 * @returns {{ known: boolean, channels: string[] }}
 */
export function fixedFeatureChannels(config, models) {
  if (!config.model_file) return { known: true, channels: [] };
  const model = (models || []).find((m) => m.path === config.model_file);
  if (!model || !Array.isArray(model.variables)) return { known: false, channels: [] };
  const tuned = new Set(config.variables || []);
  return { known: true, channels: model.variables.filter((v) => !tuned.has(v)) };
}

/**
 * The search window's width as a percentage of the variable's safety range;
 * null (rendered "—") when a bound is missing, the range is empty, or the
 * window is inverted (max below min).
 *
 * @param {number|null|undefined} min
 * @param {number|null|undefined} max
 * @param {number|null|undefined} safetyMin
 * @param {number|null|undefined} safetyMax
 * @returns {number|null}
 */
export function rangePercent(min, max, safetyMin, safetyMax) {
  if (min == null || max == null || safetyMin == null || safetyMax == null) return null;
  if (max < min) return null;
  const span = safetyMax - safetyMin;
  if (!(span > 0) || !Number.isFinite(span)) return null;
  return ((max - min) / span) * 100;
}

/**
 * One row per tuned variable of the stored draft, with its resolved bounds and
 * step, the largest change per write the draft records and the window's share
 * of the safety range. `maxStep` is null when the draft records none, or no
 * value for the knob: the environment's value of today is not the draft's.
 *
 * @param {OptimizationConfig} config
 * @param {EnvironmentDetails|null} env
 */
export function variableRows(config, env) {
  const overrides = config.variable_overrides || {};
  return (config.variables || []).map((name) => {
    const o = overrides[name] || {};
    const meta = env?.variables?.[name];
    return {
      name,
      min: o.min ?? null,
      max: o.max ?? null,
      step: o.step_size ?? null,
      maxStep: config.max_steps?.[name] ?? null,
      units: meta?.units || '',
      rangePct: rangePercent(o.min, o.max, meta?.min_value, meta?.max_value),
      unresolved: o.min == null || o.max == null || o.step_size == null,
    };
  });
}

/**
 * How many evaluations a start of `config` plans, as the service counts them:
 * the iterations plus the initial samples ({@link initialSamples}). `null`
 * when the initial-sample count cannot be told from the config alone.
 *
 * @param {OptimizationConfig|null} config
 * @returns {number|null}
 */
export function plannedEvaluations(config) {
  if (!config) return null;
  const { count } = initialSamples(config);
  return count == null ? null : (config.n_iterations ?? 20) + count;
}

/**
 * The id of the environment a run or a draft was made from. One stored before
 * environments had ids names none: it belongs to the file or plugin
 * environment of its name, whose id is that name, and never to one made in
 * the panel. The service's `GET results?environment_id=` holds the same rule.
 *
 * @param {string|null|undefined} id  as recorded
 * @param {string|null|undefined} name  the environment's, as recorded
 * @returns {string|null}
 */
export function recordedEnvironmentId(id, name) {
  return id || name || null;
}

/**
 * The id of the environment a run was made from, as its entry of the stored
 * runs or its config records it; null while neither was read.
 *
 * @param {any} info  a `GET results` entry
 * @param {OptimizationConfig|null} config
 */
export const runEnvironmentId = (info, config) =>
  recordedEnvironmentId(info?.environment_id, info?.environment) ||
  recordedEnvironmentId(config?.environment_id, config?.environment_name);

/**
 * Whether the draft was made from other content than the environment has in
 * `env`. Not told for a plugin, whose content has no revision there.
 *
 * @param {OptimizationConfig|null} config
 * @param {EnvironmentDetails|null|undefined} env
 */
export function environmentChanged(config, env) {
  const made = config?.environment_revision;
  return !!made && !!env?.revision && env.revision !== made;
}

/**
 * What the review's environment read depends on: the stored draft's
 * environment with its revision, target and tuned variables. Empty when there
 * is nothing to read.
 *
 * @param {OptimizationConfig|null} config
 * @returns {string}
 */
export function approvalEnvKey(config) {
  if (!config?.environment_name) return '';
  const { environment_name: name, control_target: target, variables } = config;
  const revision = config.environment_revision;
  return [name, target || '', ...(variables || []), ...(revision ? [revision] : [])].join('|');
}

/**
 * The review's own read of the stored draft's environment, keyed by
 * {@link approvalEnvKey} and independent of the form's pickers.
 *
 * @typedef {{
 *   key: string,
 *   details: EnvironmentDetails|null,
 *   readbacks: Record<string, number|null>,
 *   models: any[]|null,
 *   error: string|null,
 * }} ApprovalEnv
 */

/**
 * @param {string} key
 * @returns {ApprovalEnv}
 */
export function emptyApprovalEnv(key) {
  return { key, details: null, readbacks: {}, models: null, error: null };
}

/* ------------------------------------------------------------------ */
/* Start gate                                                          */
/* ------------------------------------------------------------------ */

/**
 * @typedef {{
 *   jobId: string|null,
 *   revision: string|null,
 *   config: OptimizationConfig|null,
 *   needsReview: boolean,
 *   notice: string|null,
 * }} ApprovalState
 *
 * @typedef {{ type: 'draft', jobId: string, revision: string|null, config: OptimizationConfig }
 *   | { type: 'reviewed' }
 *   | { type: 'conflict', detail?: string }
 *   | { type: 'clear' }} ApprovalEvent
 */

/** @returns {ApprovalState} */
export function approvalInit() {
  return { jobId: null, revision: null, config: null, needsReview: false, notice: null };
}

export const CHANGED_NOTICE =
  'The draft changed since it was shown. Review it again before starting.';
export const SWITCHED_NOTICE =
  'A different draft replaced the one shown. Review it before starting.';
export const CONFLICT_NOTICE =
  'The draft changed before Start reached the service, so nothing started. ' +
  'It is shown again below; review it before starting.';
/** Takes the review notice's place once acknowledged, so nothing below it moves. */
export const REVIEWED_NOTICE = 'Reviewed. Start runs exactly what is shown below.';
export const OWNER_UNKNOWN_NOTICE =
  "This session names no account, so the run's writes may be refused (owner_unknown). " +
  'On a multi-user deployment, open the panel from your own web terminal. ' +
  'On a single-user one, keep deployment.bind_address on loopback, give ' +
  'deployment.host_identity a lowercase name, and rebuild.';

/** Statuses a job never leaves (the service's `JobStatus.is_terminal`). */
export const TERMINAL_STATUSES = Object.freeze(['completed', 'error', 'cancelled']);

/**
 * @param {ApprovalState} state
 * @param {ApprovalEvent} event
 * @returns {ApprovalState}
 */
export function reduceApproval(state, event) {
  switch (event.type) {
    case 'draft':
      if (event.jobId !== state.jobId) {
        // A different draft. Its first rendering is the look only when no
        // other draft was on screen: an operator part-way through reading one
        // must not start another they never saw.
        const replacing = state.config !== null;
        return {
          jobId: event.jobId,
          revision: event.revision,
          config: event.config,
          needsReview: replacing,
          notice: replacing ? SWITCHED_NOTICE : null,
        };
      }
      if (event.revision === state.revision) return state;
      return {
        ...state,
        revision: event.revision,
        config: event.config,
        needsReview: true,
        notice: state.notice === CONFLICT_NOTICE ? CONFLICT_NOTICE : CHANGED_NOTICE,
      };
    case 'reviewed':
      return { ...state, needsReview: false, notice: state.notice ? REVIEWED_NOTICE : null };
    case 'conflict':
      return { ...state, needsReview: true, notice: CONFLICT_NOTICE };
    case 'clear':
      return approvalInit();
    default:
      return state;
  }
}

/**
 * Why a job that is not a CREATED draft cannot be started.
 *
 * @param {string} status
 * @returns {string}
 */
function notADraftReason(status) {
  if (TERMINAL_STATUSES.includes(status)) {
    return `This job has ended (${status}). Create a new draft.`;
  }
  return `This job is already under way (${status}); Start is only for a new draft.`;
}

/**
 * @typedef {{ enabled: boolean, reason: string|null, warnings: string[] }} StartGate
 */

/**
 * Whether Start may be clicked now, and why not.
 *
 * `envLoaded` says the draft's own environment has been read, so its
 * direction and per-write limits on the surface are verified, not blank.
 * `ownerKnown` is what `relay/session` said: `false` when it named no
 * account, `null` when it has not answered. Only `false` warns, and it never
 * holds Start: an owner-less start falls back to the service's own account,
 * unless the service is bound to a control-context tree (then it is refused
 * `owner_unknown`), and even the fallback is refused when a `login_tiers` map
 * exists that does not list that account. Any such refusal happens before a
 * write. A readonly run writes nothing, so it is not warned. The service
 * stays the authority.
 *
 * A draft's `start_notice` (its algorithm may not move from the current
 * setpoints) warns the same way: the operator may still start it.
 *
 * @param {ApprovalState} state
 * @param {{ job_id: string, status: string, start_notice?: string|null }|null} job
 * @param {{ starting?: boolean, envLoaded?: boolean, ownerKnown?: boolean|null }} [flags]
 * @returns {StartGate}
 */
export function startGate(
  state,
  job,
  { starting = false, envLoaded = false, ownerKnown = null } = {}
) {
  /** @type {string[]} */
  const warnings = [];
  if (job?.status === 'created') {
    if (ownerKnown === false && state.config?.execution_mode !== 'readonly') {
      warnings.push(OWNER_UNKNOWN_NOTICE);
    }
    if (job.start_notice) warnings.push(job.start_notice);
  }
  /** @param {string|null} reason */
  const held = (reason) => ({ enabled: false, reason, warnings });
  if (!job) return held('No draft to start.');
  if (job.status !== 'created') return held(notADraftReason(job.status));
  if (state.jobId !== job.job_id || !state.config) return held('The draft is still loading.');
  if (!state.revision) return held('The service sent no draft revision; Start cannot name one.');
  if (state.needsReview) return held('Review the changed draft first.');
  if (!envLoaded) return held("Direction unverified: the draft's environment is loading.");
  if (starting) return held('Starting…');
  return { enabled: true, reason: null, warnings };
}

/**
 * Whether a 409 from start means "the draft changed" (as opposed to another
 * conflict: a job already running, a non-CREATED job). Matches the service's
 * `draft_changed_409` sentence.
 *
 * @param {number} status
 * @param {string|null} detail
 * @returns {boolean}
 */
export function isDraftChangedConflict(status, detail) {
  return status === 409 && /draft changed/i.test(detail || '');
}

/* ------------------------------------------------------------------ */
/* Run controls                                                        */
/* ------------------------------------------------------------------ */

/**
 * Which run controls a job status allows: pause only from running, resume only
 * from paused (the service's CAS rule), cancel from any non-terminal status
 * other than one already cancelling.
 *
 * @param {string|null|undefined} status
 * @returns {{ pause: boolean, resume: boolean, cancel: boolean }}
 */
export function runControls(status) {
  const live = ['created', 'idle', 'submitted', 'running', 'paused'];
  return {
    pause: status === 'running',
    resume: status === 'paused',
    cancel: !!status && live.includes(status),
  };
}

/**
 * The write-authorization line for a started run, from the job's
 * `write_authorization` record. `awaiting` is the case a person must act on:
 * the run's owner approves the request from the control-target switch of
 * their own web terminal, so the line names that account and that place.
 *
 * @param {Record<string, any>|null|undefined} auth
 * @returns {{ tone: 'warn'|'ok'|'info'|'err', text: string }|null}
 */
export function authorizationNote(auth) {
  if (!auth || typeof auth !== 'object') return null;
  switch (auth.state) {
    case 'requesting':
      return { tone: 'info', text: 'Requesting write authorization…' };
    case 'awaiting':
      return {
        tone: 'warn',
        text:
          `Nothing is written until ${auth.owner || "the run's owner"} approves. ` +
          `Open the control-target switch in ${auth.owner ? `${auth.owner}'s` : 'their'} ` +
          "web terminal and approve the optimizer's request under Programs" +
          (auth.id ? ` (request ${String(auth.id).slice(0, 8)}).` : '.'),
      };
    case 'granted':
      return { tone: 'ok', text: 'Writes authorized.' };
    case 'ended':
      return {
        tone: 'err',
        // A decline, a withdrawn approval and an expiry in plain words; any
        // other end keeps the service's reason.
        text:
          authorizationEnd(auth)?.reason ??
          `Write authorization ended${auth.reason ? `: ${auth.reason}` : ''}.`,
      };
    case 'released':
      return { tone: 'info', text: 'Write authorization released.' };
    default:
      return null;
  }
}

/**
 * Where a write authorization was approved (`write_authorization.approver`).
 *
 * @type {Readonly<Record<string, string>>}
 */
const APPROVAL_SURFACES = Object.freeze({
  chip: 'the control-target switch of a web terminal',
  cli: 'the command line',
  write_switch: 'the write switch, set to allowed',
});

/**
 * @typedef {{
 *   state: string|null,
 *   owner: string|null,
 *   id: string|null,
 *   steps: number|null,
 *   approver: string|null,
 *   approvedFrom: string|null,
 *   expiresAt: number|null,
 *   channels: { channel: string, min: number, max: number }[],
 *   completion: string|null,
 * }} AuthorizationScope
 */

/**
 * What a run's write authorization covers, read from the job's
 * `write_authorization` record: the writes it allows (`steps`, one or
 * more for each evaluation and for the completion), the channels
 * and the range of each, who owns it and its request id, and once granted
 * where it was approved (`approver`, a surface) and when it expires
 * (`expires_at_ns`, as milliseconds since the epoch). A field the record does
 * not carry is null (the channels: empty): the record grows from `requesting`
 * to `granted`, and it never says how many writes were used.
 *
 * @param {Record<string, any>|null|undefined} auth
 * @returns {AuthorizationScope|null}
 */
export function authorizationScope(auth) {
  if (!auth || typeof auth !== 'object') return null;
  const text = (/** @type {unknown} */ v) => (typeof v === 'string' && v ? v : null);
  const steps = Number.isInteger(auth.steps) && auth.steps >= 0 ? auth.steps : null;
  const ns = auth.expires_at_ns;
  const channels = [];
  if (auth.channels && typeof auth.channels === 'object') {
    for (const [channel, range] of Object.entries(auth.channels)) {
      const [min, max] = Array.isArray(range) ? range : [];
      if (Number.isFinite(min) && Number.isFinite(max)) channels.push({ channel, min, max });
    }
  }
  const approver = text(auth.approver);
  return {
    state: text(auth.state),
    owner: text(auth.owner),
    id: auth.id == null ? null : String(auth.id),
    steps,
    approver,
    approvedFrom: approver ? (APPROVAL_SURFACES[approver] ?? approver) : null,
    expiresAt: typeof ns === 'number' && Number.isFinite(ns) && ns > 0 ? ns / 1e6 : null,
    channels,
    completion: text(auth.completion),
  };
}
