// @ts-check
/* OSPREY Web Terminal — operator chat: the messages queued during a turn.
 *
 * The composer stays open while the agent works, and Enter there does not start
 * a turn: the message joins the session's queue on the server. The agent takes
 * a queued message in after the tool calls it is running, inside the same turn,
 * or answers it in a turn of its own when no tool call follows. A card that
 * waits on the operator holds the turn, so the message goes after that
 * decision; it never answers the card.
 *
 * The queue is the session's, not this tab's: the server sends it whole on
 * every change, to every tab on the session, and this module draws what it is
 * sent. Each message can be taken back into the box until the agent has it.
 * The first waiting one carries the way to cut the turn short and send now. A
 * message the agent never took in (the turn was stopped, the agent ended) stays
 * listed as not sent, with a button to send it.
 *
 * @module chat-queue
 */

import { splitAttachmentBlock } from './chat-attach.js';
import { fetchQueue, queuePrompt, takeBackQueued } from './chat-client.js';
import { button, elem } from './chat-dom.js';
import { postChatNotice } from './chat-events.js';
import { chatIcon } from './chat-icons.js';
import { COMMAND_WAITS_NOTICE, TAKEN_IN_NOTICE, transportNotice } from './chat-notices.js';

/** @typedef {import('./chat-client.js').QueuedMessage} QueuedMessage */

/**
 * What the turn waits on, which decides when a queued message goes: nothing
 * (the agent works), or the kind of card that waits on the operator.
 * @typedef {null | 'question' | 'tool' | 'plan'} Waiting
 */

/** The line over a waiting message, by what the turn waits on. */
const WAITING_LABELS = {
  working: 'Queued · sent after the current step',
  question: 'Queued · sent after the question is answered',
  tool: 'Queued · sent after the decision on the card',
  plan: 'Queued · sent after the decision on the plan',
};
const HELD_LABEL = 'Not sent · the turn ended first';

/** The button that cuts the turn short, by what the turn waits on. */
const INTERRUPT_LABELS = {
  working: 'Interrupt and ask now',
  question: 'Interrupt and ask now',
  tool: 'Deny and send',
  plan: 'Keep planning and send',
};
const INTERRUPTING = 'Interrupting…';
const SEND_HELD = 'Send';

/**
 * The line over a queued message.
 * @param {QueuedMessage['state']} state
 * @param {Waiting} waiting
 * @returns {string}
 */
export function queuedLabel(state, waiting) {
  return state === 'held' ? HELD_LABEL : WAITING_LABELS[waiting ?? 'working'];
}

/**
 * The label of the button that cuts the turn short and sends the queue.
 * @param {Waiting} waiting
 * @returns {string}
 */
export function interruptLabel(waiting) {
  return INTERRUPT_LABELS[waiting ?? 'working'];
}

/**
 * What the turn waits on, from the kinds of the cards still open: an approval
 * outranks a plan, and a plan a question, because that is the decision the
 * interrupt would make.
 * @param {Iterable<string>} kinds
 * @returns {Waiting}
 */
export function waitingOn(kinds) {
  const open = new Set(kinds);
  if (open.has('tool')) return 'tool';
  if (open.has('plan')) return 'plan';
  return open.has('question') ? 'question' : null;
}

/**
 * The queue above the composer. Hidden while it is empty.
 * @param {object} actions
 * @param {(item: QueuedMessage) => void} actions.takeBack - return a message to the box
 * @param {() => Promise<boolean>} actions.interrupt - cut the turn short and send the queue;
 *   false when the agent did not take it
 * @param {(item: QueuedMessage) => void} actions.sendHeld - send a message that was not sent
 */
export function createQueueView(actions) {
  const root = elem('div', 'op-queue');
  root.setAttribute('role', 'group');
  root.setAttribute('aria-label', 'Queued messages');
  // The queue changes without the operator's doing when the agent takes a
  // message in or stops before it could.
  root.setAttribute('aria-live', 'polite');

  /** @type {QueuedMessage[]} */
  let items = [];
  /** @type {Waiting} */
  let waiting = null;
  /** The operator asked to cut the turn short; cleared when the queue next changes. */
  let interrupting = false;

  /**
   * @param {QueuedMessage} item
   * @param {boolean} first - the first waiting message carries the interrupt
   */
  function row(item, first) {
    const held = item.state === 'held';
    const el = elem('div', 'op-queued');
    el.dataset.id = item.id;
    el.dataset.state = held ? 'held' : 'waiting';
    const body = elem('div', 'op-queued-body');
    // The files a message carries travel as a block of its text: named here.
    const parts = splitAttachmentBlock(item.text);
    body.append(
      elem('p', 'op-queued-label', queuedLabel(item.state, waiting)),
      elem('p', 'op-queued-text', parts ? parts.typed : item.text)
    );
    if (parts) body.append(elem('p', 'op-queued-files', parts.names.join(', ')));
    el.append(body);
    if (held || first) {
      const action = button('op-queued-action');
      action.textContent = held ? SEND_HELD : interrupting ? INTERRUPTING : interruptLabel(waiting);
      action.disabled = !held && interrupting;
      action.addEventListener('click', () => {
        if (held) return actions.sendHeld(item);
        interrupting = true;
        paint();
        void actions.interrupt().then((taken) => {
          if (taken) return;
          interrupting = false;
          paint();
        });
      });
      el.append(action);
    }
    const remove = button('op-queued-remove');
    remove.setAttribute('aria-label', 'Take back to the input');
    remove.title = 'Back to the input';
    remove.append(chatIcon('x'));
    remove.addEventListener('click', () => actions.takeBack(item));
    el.append(remove);
    return el;
  }

  function paint() {
    root.hidden = items.length === 0;
    const firstWaiting = items.find((item) => item.state !== 'held');
    root.replaceChildren(...items.map((item) => row(item, item === firstWaiting)));
  }
  paint();

  return {
    root,
    /** The queue as last drawn. @returns {QueuedMessage[]} */
    items: () => items,
    /**
     * Draw the queue the server sent.
     * @param {QueuedMessage[]} next
     */
    render(next) {
      items = next;
      interrupting = false;
      paint();
    },
    /**
     * What the turn waits on changed: the labels follow.
     * @param {Waiting} next
     */
    setWaiting(next) {
      if (next === waiting) return;
      waiting = next;
      paint();
    },
  };
}

/**
 * The queue as the console drives it: what Enter does while a turn runs, what
 * the queue's buttons do, and how the queue the server sends reaches the view
 * and the log. The console hands in its send path and reads of its state.
 * @param {object} deps
 * @param {HTMLTextAreaElement} deps.textarea - the box a message returns to
 * @param {() => void} deps.autoResize - refit the box after a change
 * @param {() => string} deps.key - the session the console is on
 * @param {() => boolean} deps.streaming - whether a turn runs
 * @param {() => Promise<boolean>} deps.interrupt - cut the turn short and leave the queue with
 *   the agent, which answers it once the turn has ended; false when the agent did not take it
 * @param {(prompt: string, onUnsent: () => void, made?: string) => void} deps.send - start
 *   a turn
 * @param {Array<(text: string, queued?: boolean) => string>} deps.transforms - what make up
 *   the text that goes to the agent: the message with its attachments
 * @param {() => void} deps.reread - redraw the log from the transcript
 * @param {(text: string) => void} deps.interject - draw a message the agent took in
 */
export function createChatQueue(deps) {
  const { textarea } = deps;
  const view = createQueueView({
    takeBack: (item) => void takeBack(item).then((taken) => taken && returnToInput(taken.text)),
    interrupt: deps.interrupt,
    sendHeld: (item) =>
      void takeBack(item).then((taken) => taken && deliver(taken.text, taken.text)),
  });

  /** The cards that wait on the operator, by request id: each one's kind. */
  const openCards = new Map();

  /** Whether the server has said what the queue is, since the session was bound. */
  let known = false;

  /**
   * Put *text* back in the box, ahead of anything typed since.
   * @param {string} text
   */
  function returnToInput(text) {
    const typed = textarea.value.trim();
    textarea.value = typed ? `${text}\n${typed}` : text;
    deps.autoResize();
    if (!textarea.disabled) textarea.focus();
  }

  /**
   * Take *item* out of the queue. Null when the agent took it in first, or
   * another tab took it back: the queue the server sends next shows which.
   * @param {QueuedMessage} item
   * @returns {Promise<QueuedMessage | null>}
   */
  async function takeBack(item) {
    try {
      return await takeBackQueued(deps.key(), item.id);
    } catch (err) {
      const refused = /** @type {import('./chat-client.js').TransportError} */ (err);
      postChatNotice(refused?.slug === 'not_queued' ? TAKEN_IN_NOTICE : transportNotice(err));
      return null;
    }
  }

  /**
   * Hand a message to the agent: queued behind the running turn, or as a turn
   * of its own when none runs.
   * @param {string} prompt - what the operator wrote
   * @param {string} [made] - what goes to the agent, when it is already made up
   */
  function deliver(prompt, made) {
    if (!deps.streaming()) return deps.send(prompt, () => returnToInput(prompt), made);
    // The files leave the tray with the message, so what comes back to the
    // box on a failure is the message with its block.
    const sent = made ?? deps.transforms.reduce((text, transform) => transform(text, true), prompt);
    queuePrompt(deps.key(), sent).catch((err) => {
      const refused = /** @type {import('./chat-client.js').TransportError} */ (err);
      // The turn ended while the message was on its way: it starts the next one.
      if (refused?.slug === 'no_turn_running') {
        return deps.send(prompt, () => returnToInput(sent), sent);
      }
      returnToInput(sent);
      postChatNotice(transportNotice(err));
    });
  }

  return {
    root: view.root,
    deliver,
    /**
     * Whether Enter may hand *prompt* over now. A slash command typed while a
     * turn runs may not: the CLI runs a command between turns only, and what
     * it does depends on the state the turn leaves. It stays in the box and a
     * notice says why.
     * @param {string} prompt
     * @returns {boolean}
     */
    accepts(prompt) {
      if (!deps.streaming() || !prompt.startsWith('/')) return true;
      postChatNotice(COMMAND_WAITS_NOTICE);
      return false;
    },
    /**
     * One frame of the turn or the feed. The queue's own frame carries the
     * queue whole (the log draws the message the agent just took in). A card
     * that opens or closes changes what the turn waits on.
     * @param {import('./chat-client.js').ChatEvent} event
     */
    frame(event) {
      if (event.type === 'queue') {
        known = true;
        view.render(Array.isArray(event.items) ? event.items : []);
        return;
      }
      if (event.type === 'permission_request') openCards.set(event.request_id, event.kind);
      else if (event.type === 'permission_resolved') openCards.delete(event.request_id);
      else return;
      view.setWaiting(waitingOn(openCards.values()));
    },
    /**
     * The feed's opening snapshot carries the queue. A message that was waiting
     * when this tab last heard and is gone now reached the agent out of sight,
     * between this tab's own stream closing and the feed opening: it is drawn
     * when its turn still runs, and read from the transcript when it is over.
     * @param {import('./chat-client.js').ChatEvent} hello
     */
    hello(hello) {
      const now = Array.isArray(hello.queued) ? hello.queued : [];
      const listed = new Set(now.map((/** @type {QueuedMessage} */ item) => item.id));
      const gone = view.items().filter((item) => item.state === 'queued' && !listed.has(item.id));
      known = true;
      view.render(now);
      if (gone.length === 0) return;
      if (hello.in_flight) for (const item of gone) deps.interject(item.text);
      else deps.reread();
    },
    /** No agent runs: what the last one never took in is still the session's queue. */
    noAgent() {
      if (known) return;
      known = true;
      const key = deps.key();
      fetchQueue(key).then(
        (items) => {
          if (deps.key() === key) view.render(items);
        },
        () => {
          known = false; // asked again on the feed's next look
        }
      );
    },
    /** The turn is over: no card waits. */
    turnEnded() {
      openCards.clear();
      view.setWaiting(null);
    },
    /** The console moved to another session: its feed says what that one's queue holds. */
    reset() {
      openCards.clear();
      known = false;
      view.setWaiting(null);
      view.render([]);
    },
    /**
     * The operator's own Stop. An operator who stops wants control back: the
     * server holds the queue back with the interrupt, and what was waiting
     * returns to the box rather than going out, also when the stop failed.
     * @param {() => Promise<boolean>} stop - interrupt the turn
     * @returns {Promise<boolean>} what *stop* answered: whether the agent took it
     */
    async recallAfter(stop) {
      const waiting = view.items().filter((item) => item.state === 'queued');
      const taken = await stop();
      for (const item of waiting) {
        const back = await takeBackQueued(deps.key(), item.id).catch(() => null);
        if (back) returnToInput(back.text);
      }
      return taken;
    },
  };
}
