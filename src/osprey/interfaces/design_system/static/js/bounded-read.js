// @ts-check
/* One read at a time, each with a deadline.
 *
 * The timing rule for a read that a page repeats, on a poll and on a server's
 * hints. A poll never retires the read before it, so an answer slower than the
 * poll is still used and requests never pile up. A read that hangs ends at its
 * deadline as a failure the page hears about, so a server that stopped
 * answering never leaves an old answer on screen that looks current.
 *
 * latest-request.js decides which answer applies; this module decides when a
 * read starts and when it is over.
 */

import { createLatestRequest } from './latest-request.js';

/**
 * How long one read may take. It is over before the next tick of a 10 s poll,
 * and an answer that takes several seconds is still used.
 */
export const READ_DEADLINE_MS = 8000;

/**
 * @typedef {object} BoundedRead
 * @property {() => Promise<void>} now  read now, in place of a read that is
 *   out: after a gesture, whose effect that read may have missed
 * @property {() => void} hint  something changed: read now, or once more when
 *   the read that is out has ended
 * @property {() => void} tick  the poll's turn: read, unless a read is out
 * @property {() => void} cancel  drop the read that is out, unheard
 */

/**
 * One kind of repeated read. Exactly one of *onAnswer* and *onFailure* is
 * called for each read that nothing overtook; a deadline is a failure.
 * @template T
 * @param {object} spec
 * @param {(signal: AbortSignal) => Promise<T>} spec.read  one read; *signal*
 *   aborts when it is overtaken, cancelled or past its deadline
 * @param {(answer: T) => void} spec.onAnswer
 * @param {(err: unknown) => void} spec.onFailure
 * @returns {BoundedRead}
 */
export function createBoundedRead({ read, onAnswer, onFailure }) {
  const latest = createLatestRequest();
  let reading = false;
  let hinted = false;

  function cancel() {
    latest.cancel();
    reading = false;
    hinted = false;
  }

  async function now() {
    const token = latest.begin();
    reading = true;
    hinted = false;
    /** @type {ReturnType<typeof setTimeout>|undefined} */
    let timer;
    /** @type {Promise<never>} */
    const deadline = new Promise((_, reject) => {
      const overdue = new Error(`no answer within ${READ_DEADLINE_MS / 1000} s`);
      timer = setTimeout(() => reject(overdue), READ_DEADLINE_MS);
    });
    /** @type {() => void} */
    let report;
    try {
      const answer = await Promise.race([read(token.signal), deadline]);
      report = () => onAnswer(answer);
    } catch (err) {
      report = () => onFailure(err);
    }
    clearTimeout(timer);
    if (!token.isCurrent()) return;
    const again = hinted;
    // Aborts the request behind a read that ended at its deadline.
    cancel();
    report();
    if (again) hint();
  }

  function hint() {
    if (reading) hinted = true;
    else void now();
  }

  function tick() {
    if (!reading) void now();
  }

  return { now, hint, tick, cancel };
}
