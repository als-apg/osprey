// @ts-check
/**
 * OSPREY Web Terminal — operator chat: stopping the turn on screen.
 *
 * A stop is a request the agent may not take, or may take without this page
 * hearing of it. Asking is all this module does: the turn is over only when its
 * own frames say so, so nothing here ends it on screen or claims it stopped. A
 * stop that fails, or has no answer in time, is said in a notice, and the page
 * goes on following the turn.
 *
 * Stop is never locked. A press while an earlier one waits sends a new request
 * in its place.
 *
 * Each stop names the turn it is meant for, by the number of the frame that
 * started it. The page drops the request when that turn ends, and the server
 * refuses one that arrives when another turn runs, so a late stop never reaches
 * the next turn. A stop pressed before the turn has started names none: the
 * server keeps it for the prompt on its way, and the page goes on following its
 * own request until the server ends it.
 *
 * @module chat-stop
 */

import { createLatestRequest } from '/design-system/js/latest-request.js';
import { interrupt } from './chat-client.js';
import { endsTurn } from './chat-frames.js';
import { STOP_OVERTAKEN_NOTICE, stopNotice } from './chat-notices.js';

/** How long a stop waits for its answer before the page says there is none. */
export const STOP_DEADLINE_MS = 10_000;

/**
 * @param {HTMLButtonElement} button - the Stop button, `aria-busy` while a stop is asked
 * @param {object} deps
 * @param {() => string} deps.key - the session the console is on
 * @param {() => boolean} deps.sending - whether this tab's own request for a turn is open
 * @param {(message: string) => void} deps.notify - show a notice
 */
export function createTurnStop(button, { key, sending, notify }) {
  const requests = createLatestRequest();

  /**
   * The turn on screen, by the `seq` of its `turn_start`; null while this tab's
   * prompt is on its way and its turn has not started.
   * @type {number | null}
   */
  let turn = null;

  /** A stop is asked, and neither its failure nor the turn's end is known. */
  let asked = false;

  /** A stop was taken before the turn it is meant for had started. */
  let early = false;

  /** What was last said about a stop of the turn on screen; the transcript does not have it. */
  let said = '';

  /** @param {string} message */
  function say(message) {
    said = message;
    notify(message);
  }

  /** @param {boolean} on */
  function setAsked(on) {
    asked = on;
    if (on) button.setAttribute('aria-busy', 'true');
    else button.removeAttribute('aria-busy');
  }

  /** Nothing is left to stop: drop the request that may still be on its way. */
  function over() {
    requests.cancel();
    setAsked(false);
    said = '';
    early = false;
  }

  /**
   * The page is on turn *next*. A stop asked for the turn before it ends here.
   * One taken before this tab's own turn started is meant for *next*: it can
   * have reached the server before the prompt did, so it is asked again, by
   * number. Once this tab's request has closed, *next* is another prompt's turn.
   * @param {number | null} next
   */
  function onTurn(next) {
    if (turn !== null && turn !== next) {
      const overtaken = asked;
      over();
      if (overtaken) say(STOP_OVERTAKEN_NOTICE);
    }
    turn = next;
    if (!early || turn === null) return;
    early = false;
    if (sending()) void ask();
    else over();
  }

  /**
   * Ask the agent to stop the turn on screen.
   * @param {{ sendQueued?: boolean }} [options] - `sendQueued`: the agent answers
   *   the queued messages once the turn has ended
   * @returns {Promise<boolean>} whether the agent took it; false too when the
   *   turn ended first or a newer press took over, which needs no notice
   */
  async function ask({ sendQueued = false } = {}) {
    const request = requests.begin();
    setAsked(true);
    said = '';
    /** @type {ReturnType<typeof setTimeout> | undefined} */
    let timer;
    const deadline = new Promise((_resolve, reject) => {
      timer = setTimeout(() => reject(new Error('no answer to the stop')), STOP_DEADLINE_MS);
    });
    try {
      await Promise.race([
        interrupt(key(), { sendQueued, turn, signal: request.signal }),
        deadline,
      ]);
      return request.isCurrent();
    } catch (err) {
      if (!request.isCurrent()) return false;
      over();
      say(stopNotice(err));
      return false;
    } finally {
      clearTimeout(timer);
    }
  }

  return {
    ask,

    /**
     * The operator's Stop. One pressed before this tab's turn has started is
     * asked again, by number, if the turn starts all the same.
     * @returns {Promise<boolean>} whether the agent took it
     */
    async stop() {
      const unnamed = turn === null;
      const taken = await ask();
      if (!unnamed || !taken) return taken;
      if (turn !== null) return ask();
      early = true;
      return true;
    },

    /**
     * One frame of the turn or the feed: which turn is on screen, and its end.
     * @param {import('./chat-client.js').ChatEvent} event
     */
    frame(event) {
      if (event.type === 'turn_start') onTurn(event.seq ?? null);
      else if (event.type === 'hello') {
        if (!event.in_flight) over();
        onTurn(event.turn ?? null);
      } else if (endsTurn(event)) over();
    },

    /** The log was drawn again from the transcript: say again what it lost. */
    redrawn() {
      if (said) notify(said);
    },

    /** Another prompt or another session: no turn of it has started. */
    reset() {
      over();
      turn = null;
    },
  };
}
