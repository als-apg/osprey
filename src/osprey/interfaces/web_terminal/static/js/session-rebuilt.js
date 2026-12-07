/* OSPREY Web Terminal — the `rebuilt` mark against a late listing
 *
 * A `session_rebuilt` frame takes a session's `rebuilt` mark off. A listing the
 * server read before that, answered after it, still says `rebuilt: true` and
 * would put the mark back. The session model's clock orders the two: a frame
 * is noted at a new tick, a listing knows the tick it was read at, and a frame
 * newer than a listing is applied again over that listing's rows. */

/** The frames a listing must not undo: transcript id to the tick it arrived at. */
const told = new Map();

/**
 * @param {{transcript_id: string|null, rebuilt?: boolean}[]} rows
 * @param {string} transcriptId
 * @returns {boolean} whether a row carried the mark
 */
function clear(rows, transcriptId) {
  const marked = rows.filter((r) => r.transcript_id === transcriptId && r.rebuilt);
  for (const row of marked) row.rebuilt = false;
  return marked.length > 0;
}

/**
 * A `session_rebuilt` frame arrived at `tick`: take the mark off the rows held.
 * @param {{transcript_id: string|null, rebuilt?: boolean}[]} rows
 * @param {string} transcriptId
 * @param {number} tick
 * @returns {boolean} whether a row carried the mark
 */
export function toldRebuilt(rows, transcriptId, tick) {
  told.set(transcriptId, tick);
  return clear(rows, transcriptId);
}

/**
 * A listing read at tick `asOf` is in `rows`: the frames newer than it go back
 * on, and the ones it already knew are forgotten.
 * @param {{transcript_id: string|null, rebuilt?: boolean}[]} rows
 * @param {number} asOf
 */
export function keepToldRebuilt(rows, asOf) {
  for (const [transcriptId, tick] of told) {
    if (tick <= asOf) told.delete(transcriptId);
    else clear(rows, transcriptId);
  }
}
