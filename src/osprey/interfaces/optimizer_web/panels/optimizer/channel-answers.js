// @ts-check
/**
 * What the service answers on channels, asked for once each: the limits, and
 * what a channel reads. The answers are held by whoever asks, in a map: null
 * while a channel is asked for, absent when it was not.
 *
 * @module channel-answers
 */

/** @typedef {import('./api-client.js').ApiResult} ApiResult */

/** How many channels one request asks for, so its address stays short. */
const CHANNELS_PER_REQUEST = 50;

/**
 * Ask for the channels `held` has nothing on. An answer lands in the map it was
 * asked for, so a holder that starts a new map never shows an old answer. A
 * channel the service said nothing on gets the reason in its place.
 *
 * @template {{ error?: string }} T
 * @param {Map<string, T|null>} held
 * @param {string[]} names  each once
 * @param {{
 *   request: (names: string[]) => Promise<ApiResult>,
 *   pick: (answer: ApiResult, name: string) => T|null,
 *   onAnswer: () => void,
 *   key?: (name: string) => string,
 * }} options  `pick`: the answer on one channel, null when there is none;
 *   `key`: what `held` has a channel under, its name by default
 */
export function askMissing(held, names, { request, pick, onAnswer, key = (name) => name }) {
  const missing = names.filter((name) => !held.has(key(name)));
  for (let i = 0; i < missing.length; i += CHANNELS_PER_REQUEST) {
    const part = missing.slice(i, i + CHANNELS_PER_REQUEST);
    const keys = part.map(key);
    for (const at of keys) held.set(at, null);
    void request(part).then((answer) => {
      const none = /** @type {T} */ ({
        error: answer.error || 'the service gave no answer for it',
      });
      part.forEach((name, j) => held.set(keys[j], pick(answer, name) ?? none));
      onAnswer();
    });
  }
}

/**
 * The limits of one channel in an answer of `channelStates`.
 *
 * @param {ApiResult} answer
 * @param {string} name
 * @returns {import('./channel-limits.js').LimitsAnswer|null}
 */
export function pickLimits({ ok, data }, name) {
  const verdict = ok ? data?.[name] : null;
  return verdict ? { verdict } : null;
}

/**
 * What one channel reads in an answer of `channelReadings`, or why it did not
 * answer.
 *
 * @param {ApiResult} answer
 * @param {string} name
 * @returns {import('./environment-fields.js').ReadAnswer|null}
 */
export function pickReading({ ok, data }, name) {
  const reading = ok ? data?.readings?.[name] : null;
  if (reading) return { reading };
  const why = data?.unanswered?.[name];
  return why ? { error: why } : null;
}
