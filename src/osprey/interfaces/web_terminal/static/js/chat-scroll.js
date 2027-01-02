// @ts-check
/**
 * OSPREY Web Terminal — operator chat: where the log stands.
 *
 * Two rules. Output follows the end of the log only while the log stands at its
 * end, so an operator who scrolled up to read is left there. A card that waits
 * for an answer is brought into view wherever the log stands, from its top, so
 * its title and target are read first; while it waits nothing else moves the log.
 *
 * @module chat-scroll
 */

/** Distance (px) from the end within which the log counts as standing at it. */
const STICK_THRESHOLD = 40;

/** A card still waiting for the operator, or whose answer is on its way. */
const WAITING = '.op-card[data-state="pending"], .op-card[data-state="sending"]';

/**
 * @typedef {object} LogScroll
 * @property {() => void} toEnd - scroll to the latest entry
 * @property {(draw: () => void) => void} keep - run *draw*, which changes the
 *   log, and put the log where the two rules say. Every change that output
 *   makes goes through here: one that does not leaves the log short of its end,
 *   and the next one then reads as an operator who scrolled up
 */

/**
 * @param {HTMLElement} messages - the scrolling log
 * @returns {LogScroll}
 */
export function createLogScroll(messages) {
  /** The waiting card the log was last moved to, or null. */
  let shown = /** @type {Element | null} */ (null);

  const isWaiting = () => shown !== null && messages.contains(shown) && shown.matches(WAITING);
  const atEnd = () =>
    messages.scrollHeight - messages.scrollTop - messages.clientHeight < STICK_THRESHOLD;
  const toEnd = () => void (messages.scrollTop = messages.scrollHeight);

  /**
   * Move the log to a waiting card it was not moved to yet. One card at a time:
   * a second one must not take the place of the first under the pointer, so it
   * is shown once the first is answered. Near the end of the log the browser
   * stops at the end, which shows a card that fits whole.
   */
  function showCard() {
    if (messages.clientHeight === 0) {
      // A closed pane cannot scroll, and it opens at the start of the log: a
      // card that waits is to be shown once it opens.
      shown = null;
      return;
    }
    if (isWaiting()) return;
    shown = messages.querySelector(WAITING);
    if (!shown) return;
    messages.scrollTop += shown.getBoundingClientRect().top - messages.getBoundingClientRect().top;
  }

  // The pane closing or opening is a change of size, with no draw to go with it.
  if (typeof ResizeObserver !== 'undefined') new ResizeObserver(showCard).observe(messages);

  return {
    toEnd,
    keep(draw) {
      const follow = !isWaiting() && atEnd();
      draw();
      if (follow) toEnd();
      showCard();
    },
  };
}
