// @ts-check
/**
 * The messages queued during a turn (chat-queue.js):
 *   npx vitest run tests/interfaces/web_terminal/chat-queue.test.mjs
 *
 * The labels say when a queued message goes and what the interrupt would
 * decide, by what the turn waits on. createQueueView draws the queue the server
 * sends. createChatQueue routes Enter (a turn, the queue, or a refusal with its
 * reason), follows the cards that open and close, and reconciles the queue a
 * feed opens with.
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

import { qs } from '../_support/dom.mjs';

const transport = {
  queuePrompt: vi.fn(),
  fetchQueue: vi.fn(),
  takeBackQueued: vi.fn(),
};
vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/chat-client.js', () => ({
  queuePrompt: (/** @type {any[]} */ ...args) => transport.queuePrompt(...args),
  fetchQueue: (/** @type {any[]} */ ...args) => transport.fetchQueue(...args),
  takeBackQueued: (/** @type {any[]} */ ...args) => transport.takeBackQueued(...args),
  uploadChatAttachment: vi.fn(),
  removeChatAttachment: vi.fn(),
}));

const JS = '../../../src/osprey/interfaces/web_terminal/static/js';
const { createChatQueue, createQueueView, interruptLabel, queuedLabel, waitingOn } = await import(
  `${JS}/chat-queue.js`
);
const { setChatNoticeSink } = await import(`${JS}/chat-events.js`);

/** @type {string[]} */
let notices;

beforeEach(() => {
  document.body.innerHTML = '';
  notices = [];
  setChatNoticeSink((/** @type {string} */ text) => void notices.push(text));
  for (const fn of Object.values(transport)) fn.mockReset();
  transport.queuePrompt.mockResolvedValue({});
});
afterEach(() => vi.restoreAllMocks());

const settle = async () => {
  for (let i = 0; i < 5; i += 1) await Promise.resolve();
};
/** @param {string} id @param {string} text @param {'queued' | 'held'} [state] */
const item = (id, text, state = 'queued') => ({ id, text, state });
/** @param {HTMLElement} root */
const rows = (root) => /** @type {HTMLElement[]} */ ([...root.querySelectorAll('.op-queued')]);
/** @param {HTMLElement} root @param {string} cls */
const texts = (root, cls) => [...root.querySelectorAll(`.${cls}`)].map((el) => el.textContent);

describe('the labels', () => {
  test.each([
    [null, 'Queued · sent after the current step', 'Interrupt and ask now'],
    ['question', 'Queued · sent after the question is answered', 'Interrupt and ask now'],
    ['tool', 'Queued · sent after the decision on the card', 'Deny and send'],
    ['plan', 'Queued · sent after the decision on the plan', 'Keep planning and send'],
  ])('while the turn waits on %s', (waiting, label, action) => {
    expect(queuedLabel('queued', waiting)).toBe(label);
    expect(interruptLabel(waiting)).toBe(action);
  });

  test('a held message says it was not sent, whatever the turn waits on', () => {
    expect(queuedLabel('held', null)).toBe('Not sent · the turn ended first');
    expect(queuedLabel('held', 'tool')).toBe('Not sent · the turn ended first');
  });

  test.each([
    [[], null],
    [['question'], 'question'],
    [['question', 'plan'], 'plan'],
    [['plan', 'tool', 'question'], 'tool'],
    [['something-new'], null],
  ])('open cards %j make the turn wait on %s', (kinds, waiting) => {
    expect(waitingOn(kinds)).toBe(waiting);
  });
});

describe('createQueueView', () => {
  const actions = () => ({
    takeBack: vi.fn(),
    interrupt: vi.fn(() => Promise.resolve(true)),
    sendHeld: vi.fn(),
  });

  test('is hidden until the server sends a queue that holds something', () => {
    const view = createQueueView(actions());
    expect(view.root.hidden).toBe(true);
    view.render([item('a', 'first')]);
    expect(view.root.hidden).toBe(false);
    view.render([]);
    expect(view.root.hidden).toBe(true);
    expect(rows(view.root)).toHaveLength(0);
  });

  test('each message has its own row, in the order sent', () => {
    const view = createQueueView(actions());
    view.render([item('a', 'first'), item('b', 'second')]);

    expect(texts(view.root, 'op-queued-text')).toEqual(['first', 'second']);
    expect(rows(view.root).map((row) => row.dataset.id)).toEqual(['a', 'b']);
    expect(rows(view.root).map((row) => row.dataset.state)).toEqual(['waiting', 'waiting']);
  });

  test('only the first waiting message carries the interrupt; each one can be taken back', () => {
    const view = createQueueView(actions());
    view.render([item('a', 'first'), item('b', 'second')]);

    expect(texts(view.root, 'op-queued-action')).toEqual(['Interrupt and ask now']);
    expect(view.root.querySelectorAll('.op-queued-remove')).toHaveLength(2);
  });

  test('the labels follow what the turn waits on', () => {
    const view = createQueueView(actions());
    view.render([item('a', 'first')]);
    view.setWaiting('tool');

    expect(texts(view.root, 'op-queued-label')).toEqual([
      'Queued · sent after the decision on the card',
    ]);
    expect(texts(view.root, 'op-queued-action')).toEqual(['Deny and send']);

    view.setWaiting(null);
    expect(texts(view.root, 'op-queued-label')).toEqual(['Queued · sent after the current step']);
  });

  test('a held message is marked not sent and offers Send', () => {
    const calls = actions();
    const view = createQueueView(calls);
    view.render([item('a', 'first', 'held')]);

    expect(rows(view.root)[0].dataset.state).toBe('held');
    expect(texts(view.root, 'op-queued-label')).toEqual(['Not sent · the turn ended first']);
    const send = /** @type {HTMLButtonElement} */ (qs(view.root, '.op-queued-action'));
    expect(send.textContent).toBe('Send');
    send.click();
    expect(calls.sendHeld).toHaveBeenCalledWith(item('a', 'first', 'held'));
    expect(calls.interrupt).not.toHaveBeenCalled();
  });

  test('the interrupt is asked once, and shows that it is under way', () => {
    const calls = actions();
    calls.interrupt.mockReturnValue(new Promise(() => {}));
    const view = createQueueView(calls);
    view.render([item('a', 'first')]);
    /** @type {HTMLButtonElement} */ (qs(view.root, '.op-queued-action')).click();

    const button = /** @type {HTMLButtonElement} */ (qs(view.root, '.op-queued-action'));
    expect(button.disabled).toBe(true);
    expect(button.textContent).toBe('Interrupting…');
    expect(calls.interrupt).toHaveBeenCalledTimes(1);
  });

  test('an interrupt the agent did not take leaves the button usable', async () => {
    const calls = actions();
    calls.interrupt.mockResolvedValue(false);
    const view = createQueueView(calls);
    view.render([item('a', 'first')]);
    /** @type {HTMLButtonElement} */ (qs(view.root, '.op-queued-action')).click();
    await settle();

    const button = /** @type {HTMLButtonElement} */ (qs(view.root, '.op-queued-action'));
    expect(button.disabled).toBe(false);
    expect(button.textContent).toBe('Interrupt and ask now');
  });

  test('take-back names the message it is on', () => {
    const calls = actions();
    const view = createQueueView(calls);
    view.render([item('a', 'first'), item('b', 'second')]);
    /** @type {HTMLButtonElement} */ (view.root.querySelectorAll('.op-queued-remove')[1]).click();

    expect(calls.takeBack).toHaveBeenCalledWith(item('b', 'second'));
  });

  test('a message that carries files shows what was typed and names the files', () => {
    const view = createQueueView(actions());
    const text =
      'what is in this?\n\nAttached files (read them with the Read tool):\n' +
      '- /store/0123456789abcdef-shot.png (image/png, 10 B)';
    view.render([item('a', text)]);

    expect(texts(view.root, 'op-queued-text')).toEqual(['what is in this?']);
    expect(texts(view.root, 'op-queued-files')).toEqual(['shot.png']);
  });

  test('the queue is a labelled group that announces its changes, with real buttons', () => {
    const view = createQueueView(actions());
    view.render([item('a', 'first')]);

    expect(view.root.getAttribute('role')).toBe('group');
    expect(view.root.getAttribute('aria-label')).toBe('Queued messages');
    expect(view.root.getAttribute('aria-live')).toBe('polite');
    expect(qs(view.root, '.op-queued-action').tagName).toBe('BUTTON');
    expect(qs(view.root, '.op-queued-remove').getAttribute('aria-label')).toMatch(
      /back to the input/
    );
  });
});

describe('createChatQueue', () => {
  /** @param {{ streaming?: boolean }} [state] */
  function mount(state = {}) {
    const textarea = document.createElement('textarea');
    document.body.append(textarea);
    const console_ = { streaming: state.streaming ?? true, key: 'K1' };
    const deps = {
      textarea,
      autoResize: vi.fn(),
      key: () => console_.key,
      streaming: () => console_.streaming,
      interrupt: vi.fn(async () => true),
      send: vi.fn(),
      transforms: /** @type {Array<(text: string, queued?: boolean) => string>} */ ([]),
      reread: vi.fn(),
      interject: vi.fn(),
    };
    const queue = createChatQueue(deps);
    document.body.append(queue.root);
    return { queue, deps, textarea, console_ };
  }

  describe('Enter', () => {
    test('with no turn running starts a turn', () => {
      const { queue, deps } = mount({ streaming: false });
      queue.deliver('read the orbit');

      expect(deps.send).toHaveBeenCalledWith('read the orbit', expect.any(Function), undefined);
      expect(transport.queuePrompt).not.toHaveBeenCalled();
    });

    test('while a turn runs queues on the server, and draws nothing by itself', async () => {
      const { queue, deps } = mount();
      queue.deliver('and the tunes?');
      await settle();

      expect(transport.queuePrompt).toHaveBeenCalledWith('K1', 'and the tunes?');
      expect(deps.send).not.toHaveBeenCalled();
      // The row comes from the queue the server sends, not from this tab.
      expect(rows(queue.root)).toHaveLength(0);
    });

    test('a queued message takes its files with it, without drawing them on a bubble', () => {
      const { queue, deps } = mount();
      deps.transforms.push((text, queued) => `${text} +files(${queued})`);
      queue.deliver('what is in this?');

      expect(transport.queuePrompt).toHaveBeenCalledWith('K1', 'what is in this? +files(true)');
    });

    test('a turn that ended while the message was on its way gets it as its next prompt', async () => {
      transport.queuePrompt.mockRejectedValue({ status: 409, slug: 'no_turn_running' });
      const { queue, deps } = mount();
      queue.deliver('and the tunes?');
      await settle();

      expect(deps.send).toHaveBeenCalledWith(
        'and the tunes?',
        expect.any(Function),
        'and the tunes?'
      );
      expect(notices).toEqual([]);
    });

    test('a message the server could not queue returns to the box with a notice', async () => {
      transport.queuePrompt.mockRejectedValue({ status: 503 });
      const { queue, textarea } = mount();
      queue.deliver('and the tunes?');
      await settle();

      expect(textarea.value).toBe('and the tunes?');
      expect(notices).toHaveLength(1);
    });

    test('a slash command while a turn runs is refused with its reason', () => {
      const { queue } = mount();

      expect(queue.accepts('/compact')).toBe(false);
      expect(notices).toEqual([
        'A slash command runs between turns. Send it when the agent has finished.',
      ]);
    });

    test('a slash command with no turn running, and text at any time, are accepted', () => {
      expect(mount({ streaming: false }).queue.accepts('/compact')).toBe(true);
      expect(mount().queue.accepts('and the tunes?')).toBe(true);
      expect(notices).toEqual([]);
    });
  });

  describe('the frames', () => {
    test('a queue frame is drawn as sent', () => {
      const { queue } = mount();
      queue.frame({ type: 'queue', items: [item('a', 'first'), item('b', 'second')] });

      expect(texts(queue.root, 'op-queued-text')).toEqual(['first', 'second']);
      queue.frame({ type: 'queue', items: [], delivered: { id: 'a', text: 'first' } });
      expect(queue.root.hidden).toBe(true);
    });

    test.each([
      ['question', 'Queued · sent after the question is answered', 'Interrupt and ask now'],
      ['tool', 'Queued · sent after the decision on the card', 'Deny and send'],
      ['plan', 'Queued · sent after the decision on the plan', 'Keep planning and send'],
    ])('a pending %s card changes the labels, and its answer changes them back', (kind, l, a) => {
      const { queue } = mount();
      queue.frame({ type: 'queue', items: [item('a', 'first')] });
      queue.frame({ type: 'permission_request', request_id: 'r1', kind });

      expect(texts(queue.root, 'op-queued-label')).toEqual([l]);
      expect(texts(queue.root, 'op-queued-action')).toEqual([a]);

      queue.frame({ type: 'permission_resolved', request_id: 'r1' });
      expect(texts(queue.root, 'op-queued-label')).toEqual([
        'Queued · sent after the current step',
      ]);
      expect(texts(queue.root, 'op-queued-action')).toEqual(['Interrupt and ask now']);
    });

    test('the end of the turn clears what it waited on', () => {
      const { queue } = mount();
      queue.frame({ type: 'permission_request', request_id: 'r1', kind: 'tool' });
      queue.turnEnded();
      queue.frame({ type: 'queue', items: [item('a', 'first')] });

      expect(texts(queue.root, 'op-queued-action')).toEqual(['Interrupt and ask now']);
    });
  });

  describe('the buttons', () => {
    test('the interrupt goes out once and stays under way when the agent took it', async () => {
      const { queue, deps } = mount();
      queue.frame({ type: 'queue', items: [item('a', 'first')] });
      /** @type {HTMLButtonElement} */ (qs(queue.root, '.op-queued-action')).click();
      await settle();

      expect(deps.interrupt).toHaveBeenCalledTimes(1);
      expect(texts(queue.root, 'op-queued-action')).toEqual(['Interrupting…']);
    });

    test('take-back removes the message on the server and returns it ahead of newer text', async () => {
      transport.takeBackQueued.mockResolvedValue(item('a', 'first'));
      const { queue, textarea } = mount();
      queue.frame({ type: 'queue', items: [item('a', 'first')] });
      textarea.value = 'half a thought';
      /** @type {HTMLButtonElement} */ (qs(queue.root, '.op-queued-remove')).click();
      await settle();

      expect(transport.takeBackQueued).toHaveBeenCalledWith('K1', 'a');
      expect(textarea.value).toBe('first\nhalf a thought');
    });

    test('a message the agent took in first cannot be taken back, and says so', async () => {
      transport.takeBackQueued.mockRejectedValue({ status: 404, slug: 'not_queued' });
      const { queue, textarea } = mount();
      queue.frame({ type: 'queue', items: [item('a', 'first')] });
      /** @type {HTMLButtonElement} */ (qs(queue.root, '.op-queued-remove')).click();
      await settle();

      expect(textarea.value).toBe('');
      expect(notices).toEqual(['The agent already has that message.']);
    });

    test('Send on a held message takes it out of the queue and sends it as it was', async () => {
      transport.takeBackQueued.mockResolvedValue(item('a', 'first', 'held'));
      const { queue, deps } = mount({ streaming: false });
      queue.frame({ type: 'queue', items: [item('a', 'first', 'held')] });
      /** @type {HTMLButtonElement} */ (qs(queue.root, '.op-queued-action')).click();
      await settle();

      expect(transport.takeBackQueued).toHaveBeenCalledWith('K1', 'a');
      expect(deps.send).toHaveBeenCalledWith('first', expect.any(Function), 'first');
    });

    test.each([
      ['took', true],
      ['did not take', false],
    ])('a Stop the agent %s returns what was waiting to the box', async (_how, taken) => {
      transport.takeBackQueued.mockImplementation(async (_key, id) =>
        item(id, id === 'a' ? 'first' : 'second', 'held')
      );
      const { queue, textarea } = mount();
      queue.frame({ type: 'queue', items: [item('a', 'first'), item('b', 'second')] });
      const stop = vi.fn(async () => taken);
      expect(await queue.recallAfter(stop)).toBe(taken);

      expect(stop).toHaveBeenCalledTimes(1);
      expect(transport.takeBackQueued.mock.calls).toEqual([
        ['K1', 'a'],
        ['K1', 'b'],
      ]);
      expect(textarea.value).toBe('second\nfirst');
    });
  });

  describe('a feed that opens', () => {
    test('draws the queue its snapshot carries', () => {
      const { queue, deps } = mount();
      queue.hello({ type: 'hello', in_flight: true, queued: [item('a', 'first')] });

      expect(texts(queue.root, 'op-queued-text')).toEqual(['first']);
      expect(deps.interject).not.toHaveBeenCalled();
      expect(deps.reread).not.toHaveBeenCalled();
    });

    test('a waiting message gone from the snapshot of a running turn is drawn in the log', () => {
      const { queue, deps } = mount();
      queue.frame({ type: 'queue', items: [item('a', 'first')] });
      queue.hello({ type: 'hello', in_flight: true, queued: [] });

      expect(deps.interject).toHaveBeenCalledWith('first');
      expect(queue.root.hidden).toBe(true);
    });

    test('one gone with its turn over is read from the transcript', () => {
      const { queue, deps } = mount();
      queue.frame({ type: 'queue', items: [item('a', 'first')] });
      queue.hello({ type: 'hello', in_flight: false, queued: [] });

      expect(deps.reread).toHaveBeenCalledTimes(1);
      expect(deps.interject).not.toHaveBeenCalled();
    });

    test('with no agent running, shows what the last one never took in', async () => {
      transport.fetchQueue.mockResolvedValue([item('a', 'first', 'held')]);
      const { queue } = mount({ streaming: false });
      queue.noAgent();
      queue.noAgent(); // the feed looks again: asked once
      await settle();

      expect(transport.fetchQueue).toHaveBeenCalledTimes(1);
      expect(texts(queue.root, 'op-queued-label')).toEqual(['Not sent · the turn ended first']);
    });

    test('a move to another session empties the view until that one says its queue', async () => {
      transport.fetchQueue.mockResolvedValue([]);
      const { queue, console_ } = mount();
      queue.frame({ type: 'queue', items: [item('a', 'first')] });
      console_.key = 'K2';
      queue.reset();

      expect(queue.root.hidden).toBe(true);
      queue.noAgent();
      expect(transport.fetchQueue).toHaveBeenCalledWith('K2');
    });
  });
});
