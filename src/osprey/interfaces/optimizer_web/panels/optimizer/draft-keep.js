// @ts-check
/**
 * How long the service keeps a draft that has not started, and what the
 * review says about it.
 *
 * The service drops an unstarted draft (a job in the `created` state)
 * {@link DRAFT_KEPT_MS} after its last save: creating it and each edit start
 * that time again, and a read never does. It reports when the draft was
 * created (`created_at`), not when it was last saved and not when it will be
 * dropped. So the panel counts from the later of the creation and the last
 * save it saw: its own save, or a new revision the poll read. A save the
 * panel did not see (an edit made before it was opened) makes that count end
 * too early. A read of the draft well after the count ended shows this, and
 * the review then states the rule in place of a count.
 *
 * The draft is no longer kept when the count has ended, or when the poll
 * finds no current job where it held the draft: the service clears that
 * pointer only when its job is gone. The review then says so, holds Start
 * and offers to set the draft up again from its values.
 *
 * `reduce` (store.js) keeps the {@link DraftKeep} record with the functions
 * here; the review reads it with {@link keepNow}. Nothing here reads a clock.
 *
 * @module draft-keep
 */

/**
 * @typedef {import('./approval-model.js').ApprovalState} ApprovalState
 * @typedef {import('./approval-model.js').OptimizationConfig} OptimizationConfig
 *
 * The draft the service no longer keeps, as the panel last read it.
 * @typedef {{ job: any, config: OptimizationConfig|null }} GoneDraft
 *
 * What the panel knows of how long the current draft is kept: `jobId` names
 * the draft, `savedAt` is when the panel saw it saved (null: not since it was
 * created), `seenAt` when the poll last read it. `gone` is set when the poll
 * found the draft gone.
 * @typedef {{ jobId: string|null, savedAt: number|null, seenAt: number|null,
 *   gone: GoneDraft|null }} DraftKeep
 *
 * What the review says: the time left (`next`: the milliseconds until that
 * line changes), the rule alone, or that the draft is gone.
 * @typedef {{ kind: 'left'|'rule'|'gone', text: string, warn: boolean,
 *   next: number|null }} Keep
 */

/**
 * How long the service keeps an unstarted draft after its last save: the
 * service's `CREATED_STATE_TTL_SECONDS` (600 s, in
 * `osprey_optimizer.utils.redis_state_store`). The service does not report
 * it, so the panel holds the same value.
 */
export const DRAFT_KEPT_MS = 600 * 1000;

/** Under this much time left, the line is a warning. */
export const KEEP_WARN_MS = 2 * 60 * 1000;

/**
 * How long after the count ended a read of the draft must be to show that
 * the count was wrong: room for a read in flight and for a small difference
 * between the clocks of the browser and the service.
 */
export const SEEN_AFTER_MS = 5000;

export const KEEP_RULE = `An unstarted draft is kept for ${DRAFT_KEPT_MS / 60000} minutes after its last save.`;
export const DRAFT_GONE = 'This draft is no longer kept. Set it up again.';

/** @type {Keep} */
const RULE = Object.freeze({ kind: 'rule', text: KEEP_RULE, warn: false, next: null });
/** @type {Keep} */
const GONE = Object.freeze({ kind: 'gone', text: DRAFT_GONE, warn: true, next: null });

/** @returns {DraftKeep} */
export function keepInit() {
  return { jobId: null, savedAt: null, seenAt: null, gone: null };
}

/**
 * After a save of the draft `jobId` answered at `at`: the service keeps it
 * from then. An event without a time changes nothing.
 *
 * @param {DraftKeep} keep
 * @param {string} jobId
 * @param {number|undefined} at
 * @returns {DraftKeep}
 */
export function keepAfterSave(keep, jobId, at) {
  if (at === undefined) return keep;
  const seenAt = keep.jobId === jobId ? keep.seenAt : null;
  return { jobId, savedAt: at, seenAt, gone: null };
}

/**
 * After the panel read a draft's stored config at `at`: a new revision of
 * the draft it holds was saved since the last read.
 *
 * @param {DraftKeep} keep
 * @param {ApprovalState} approval  the approval state before the read
 * @param {{ jobId: string, revision: string|null, at?: number }} read
 * @returns {DraftKeep}
 */
export function keepAfterConfig(keep, approval, { jobId, revision, at }) {
  if (approval.jobId !== jobId || approval.revision === revision) return keep;
  return keepAfterSave(keep, jobId, at);
}

/**
 * After the poll read the current job at `at` (`null`: there is none).
 *
 * @param {DraftKeep} keep
 * @param {{ job: any, approval: ApprovalState, setup: unknown }} held
 *   the state before the read
 * @param {any} job
 * @param {number} at
 * @returns {DraftKeep}
 */
export function keepAfterRead(keep, held, job, at) {
  if (job?.status === 'created') {
    const savedAt = job.job_id === keep.jobId ? keep.savedAt : null;
    return { jobId: job.job_id, savedAt, seenAt: at, gone: null };
  }
  if (job) return keep.jobId === null && !keep.gone ? keep : keepInit();
  // No current job where a draft was: the service dropped it. A set-up open
  // meanwhile is left alone; only the review says so.
  const was = held.job;
  if (was?.status !== 'created' || held.setup) return keep;
  const config = held.approval.jobId === was.job_id ? held.approval.config : null;
  return { ...keep, gone: { job: was, config } };
}

/**
 * The record once the operator sets something up: a draft that is gone is
 * no longer the subject.
 *
 * @param {DraftKeep} keep
 * @returns {DraftKeep}
 */
export function keepForgetGone(keep) {
  return keep.gone ? { ...keep, gone: null } : keep;
}

/**
 * @param {number} n
 * @param {string} unit
 */
const count = (n, unit) => `${n} more ${unit}${n === 1 ? '' : 's'}`;

/**
 * The line for `ms` milliseconds left: whole minutes (rounded down), and
 * seconds in the last minute.
 *
 * @param {number} ms  more than zero
 * @returns {Keep}
 */
function timeLeft(ms) {
  const seconds = Math.ceil(ms / 1000);
  const warn = seconds * 1000 < KEEP_WARN_MS;
  if (seconds < 60) {
    const text = `This draft is kept for ${count(seconds, 'second')}.`;
    return { kind: 'left', text, warn, next: ms - (seconds - 1) * 1000 };
  }
  const minutes = Math.floor(seconds / 60);
  const text = `This draft is kept for ${count(minutes, 'minute')}.`;
  return { kind: 'left', text, warn, next: ms - (minutes * 60 - 1) * 1000 };
}

/**
 * What the review says, at `now`, about how long its draft is kept.
 *
 * @param {{ job: any, draftKeep: DraftKeep }} state
 * @param {number} now  epoch ms
 * @returns {Keep}
 */
export function keepNow({ job, draftKeep: keep }, now) {
  if (!job) return keep.gone ? GONE : RULE;
  if (job.status !== 'created') return RULE;
  const created = Date.parse(job.created_at ?? '');
  const ours = keep.jobId === job.job_id;
  const saved = ours ? keep.savedAt : null;
  let from = created;
  if (saved !== null) from = Number.isFinite(created) ? Math.max(saved, created) : saved;
  if (!Number.isFinite(from)) return RULE;
  const end = from + DRAFT_KEPT_MS;
  // Read alive well after the count ended: a save the panel did not see.
  if (ours && keep.seenAt !== null && keep.seenAt > end + SEEN_AFTER_MS) return RULE;
  return end > now ? timeLeft(end - now) : GONE;
}
