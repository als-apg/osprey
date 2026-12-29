// @ts-check
/**
 * The review dialog for programs' write requests (write-request-review.js):
 *   npx vitest run tests/interfaces/web_terminal/write-request-review.test.mjs
 *
 * What is pinned: the dialog lists the requests waiting on this login and
 * shows the selected one's card; it keeps one size while another request is
 * chosen; Approve and Decline post to their routes with the session the chip
 * read, and a refusal is shown in the route's own sentence; Approve waits for
 * a card the server marked approvable; only an open that names no request
 * selects one by itself, so after an answer, or once the selected request
 * leaves the list, nothing is selected until a row is clicked, and a second
 * open or a panel's message never swaps the request on screen; a listing
 * re-read that fails keeps the list under a notice; the answer to the last
 * waiting request closes it and a toast at the control-target row names the
 * answer, while a refused answer and other waiting requests keep it open;
 * Escape and Close dismiss it and give focus back; and the message a panel
 * posts opens it only from the terminal's own origin, from a panel frame,
 * with a request id or none.
 *
 * Seams: control-target-chip.js is mocked — `targetRequest` is the server
 * (a table of answers per route), `getState` the chip's reading (its
 * `session_id`), `subscribe` its renders. The dialog's rendering and its
 * card are real.
 */

import { afterEach, beforeAll, beforeEach, describe, expect, test, vi } from 'vitest';

const chip = vi.hoisted(() => {
  class TargetRequestError extends Error {
    /** @param {string} message @param {number} status @param {any} detail */
    constructor(message, status, detail) {
      super(message);
      this.status = status;
      this.detail = detail;
    }
  }
  return {
    TargetRequestError,
    /** @type {Record<string, any> | null} */
    state: null,
    /** @type {Set<() => void>} */
    listeners: new Set(),
    refetch: vi.fn(async () => {}),
    /** @type {Array<{path: string, method: string, json: any}>} */
    calls: [],
    /** @type {(path: string, method: string, json: any) => any} */
    answer: () => null,
  };
});

vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/control-target-chip.js', () => ({
  TargetRequestError: chip.TargetRequestError,
  getChipElement: () => document.querySelector('#chip'),
  getState: () => chip.state,
  isPending: () => false,
  refetch: chip.refetch,
  subscribe: (/** @type {() => void} */ fn) => {
    chip.listeners.add(fn);
    return () => chip.listeners.delete(fn);
  },
  targetRequest: async (/** @type {string} */ path, /** @type {any} */ opts = {}) => {
    const method = opts.method ?? 'GET';
    chip.calls.push({ path, method, json: opts.json ?? null });
    return chip.answer(path, method, opts.json ?? null);
  },
}));

import {
  APPROVING_SENTENCE,
  CHOOSE_SENTENCE,
  GONE_SENTENCE,
  NONE_WAITING_SENTENCE,
  STALE_LIST_SENTENCE,
  REVIEW_MESSAGE,
  closeWriteRequestReview,
  isReviewOpen,
  listenForReviewMessages,
  openWriteRequestReview,
} from '../../../src/osprey/interfaces/web_terminal/static/js/write-request-review.js';

const BASE = '/api/terminal/write-authorizations';
const A = 'a'.repeat(32);
const B = 'b'.repeat(32);

/** A request as the listing sends it, and as its card. */
const requestOf = (/** @type {string} */ id, /** @type {object} */ o = {}) => ({
  id,
  holder: 'optimizer',
  target: 'standin',
  label: id === A ? 'run-42' : 'run-43',
  completion: 'apply_best',
  steps: id === A ? 12 : 48,
  lease_s: 60,
  expires_at: '2026-11-30T12:00:00+00:00',
  expires_in_s: id === A ? 480 : 240,
  channels:
    id === A
      ? [{ address: 'SR:A', min: 1, max: 9 }]
      : [
          { address: 'SR:B', min: 0, max: 1 },
          { address: 'SR:C', min: 0, max: 1 },
        ],
  ...o,
});
const cardOf = (/** @type {string} */ id, /** @type {object} */ o = {}) =>
  requestOf(id, {
    channels: requestOf(id).channels.map((c) => ({
      ...c,
      limit_min: -10,
      limit_max: 10,
      current: 0.5,
    })),
    approvable: true,
    refusal: null,
    view_id: `v-${id[0]}`,
    limits_note: 'A write the limits database refuses still costs its step.',
    ...o,
  });

/** What the server holds: the waiting requests, and per id its card. */
let waiting = [requestOf(A), requestOf(B)];
/** @type {Record<string, any>} */
let cards = {};
/** Answers to POSTs, by route, in order; an Error is thrown. */
/** @type {Record<string, any[]>} */
let posts = {};

function serve() {
  chip.answer = (path, method) => {
    if (method === 'GET' && path === BASE) return { login: 'alice', requests: waiting };
    if (method === 'GET' && path.startsWith(`${BASE}/requests/`)) {
      const id = path.slice(`${BASE}/requests/`.length);
      const card = cards[id] ?? cardOf(id);
      if (card instanceof Error) throw card;
      return card;
    }
    const queued = posts[path]?.shift();
    if (queued instanceof Error) throw queued;
    return queued ?? {};
  };
}

async function flush() {
  for (let i = 0; i < 8; i++) await new Promise((r) => setTimeout(r, 0));
}

const dialog = () => /** @type {HTMLElement} */ (document.querySelector('.wa-review-dialog'));
const items = () =>
  /** @type {HTMLButtonElement[]} */ ([...document.querySelectorAll('.wa-review-item')]);
const detail = () => /** @type {HTMLElement} */ (document.querySelector('.wa-review-detail'));
const approveBtn = () =>
  /** @type {HTMLButtonElement} */ (document.querySelector('.wa-review-approve'));
const declineBtn = () =>
  /** @type {HTMLButtonElement} */ (document.querySelector('.wa-review-decline'));
const status = () => /** @type {HTMLElement} */ (document.querySelector('.wa-review-status'));
const sentence = () => document.querySelector('.wa-review-sentence')?.textContent ?? '';
const posted = () => chip.calls.filter((c) => c.method === 'POST');
const listings = () => chip.calls.filter((c) => c.method === 'GET' && c.path === BASE);

/** The panel frame a message may come from, as the hub embeds one. */
let panelFrame = /** @type {HTMLIFrameElement} */ (/** @type {unknown} */ (null));

beforeAll(() => {
  listenForReviewMessages((source) => source !== null && source === panelFrame?.contentWindow);
});

beforeEach(() => {
  chip.state = { session_id: 'sess' };
  chip.calls = [];
  chip.listeners.clear();
  chip.refetch.mockClear();
  waiting = [requestOf(A), requestOf(B)];
  cards = {};
  posts = {};
  serve();
  document.body.innerHTML = '<button id="opener" type="button">open</button>';
  panelFrame = document.createElement('iframe');
  panelFrame.className = 'panel-iframe';
  document.body.append(panelFrame);
});

afterEach(() => {
  closeWriteRequestReview();
  document.body.innerHTML = '';
});

describe('what it shows', () => {
  test('lists the waiting requests and shows the first one’s card', async () => {
    openWriteRequestReview();
    await flush();

    expect(dialog().getAttribute('role')).toBe('dialog');
    expect(dialog().getAttribute('aria-modal')).toBe('true');
    expect(document.querySelector('.wa-review-sub')?.textContent).toBe(
      '2 requests waiting for alice'
    );
    expect(items().map((b) => b.dataset.request)).toEqual([A, B]);
    const first = items()[0];
    expect(first.getAttribute('aria-current')).toBe('true');
    expect(first.querySelector('.wa-review-item-title')?.textContent).toBe('run-42');
    expect(first.querySelector('.wa-review-item-facts')?.textContent).toBe(
      'optimizer · 1 channel · 12 writes'
    );
    expect(first.querySelector('.wa-review-item-left')?.textContent).toBe('expires in 8 min');
    expect(items()[1].getAttribute('aria-current')).toBe('false');

    const card = /** @type {HTMLElement} */ (detail().querySelector('.wa-card'));
    expect(card.dataset.request).toBe(A);
    expect(card.querySelector('.wa-current')?.textContent).toBe('0.5');
    expect(card.querySelector('.wa-note')?.textContent).toContain('still costs its step');
    expect(sentence()).toBe(
      'Approving lets optimizer write this channel on standin, inside the ranges shown, ' +
        'in at most 12 write calls.'
    );
    expect(approveBtn().disabled).toBe(false);
    expect(declineBtn().disabled).toBe(false);
  });

  test('opens on the request it is asked for', async () => {
    openWriteRequestReview(B);
    await flush();
    expect(items()[1].getAttribute('aria-current')).toBe('true');
    expect(detail().querySelector('.wa-card')?.getAttribute('data-request')).toBe(B);
    expect(chip.calls.some((c) => c.path === `${BASE}/requests/${A}`)).toBe(false);
  });

  test('keeps one size: choosing another request changes nothing on the dialog box', async () => {
    openWriteRequestReview();
    await flush();
    const box = dialog();
    const columns = [document.querySelector('.wa-review-list'), detail()];
    const before = { cls: box.className, style: box.getAttribute('style') };

    items()[1].click();
    await flush();

    expect(detail().querySelector('.wa-card')?.getAttribute('data-request')).toBe(B);
    expect(dialog()).toBe(box);
    expect({ cls: box.className, style: box.getAttribute('style') }).toEqual(before);
    expect(box.className).toBe('wa-review-dialog');
    expect([document.querySelector('.wa-review-list'), detail()]).toEqual(columns);
  });

  test('says it is reading while a card’s current values are read', async () => {
    /** @type {(card: any) => void} */
    let release = () => {};
    const answer = chip.answer;
    chip.answer = (path, method, json) =>
      path === `${BASE}/requests/${A}`
        ? new Promise((resolve) => {
            release = resolve;
          })
        : answer(path, method, json);
    openWriteRequestReview();
    await flush();
    expect(detail().querySelector('.osprey-loading')).not.toBeNull();
    expect(detail().textContent).toContain('Reading current values');
    expect(approveBtn().disabled).toBe(true);

    release(cardOf(A));
    await flush();
    expect(detail().querySelector('.wa-card')).not.toBeNull();
    expect(approveBtn().disabled).toBe(false);
  });

  test('a request asked for that no longer waits says so, and selects none', async () => {
    openWriteRequestReview('c'.repeat(32));
    await flush();
    expect(status().textContent).toBe(GONE_SENTENCE);
    expect(items().map((b) => b.getAttribute('aria-current'))).toEqual(['false', 'false']);
    expect(detail().textContent).toContain(CHOOSE_SENTENCE);
    expect(detail().textContent).toContain(GONE_SENTENCE);
    expect(approveBtn().disabled).toBe(true);
    expect(declineBtn().disabled).toBe(true);
  });

  test('the selected request leaving the list leaves nothing selected', async () => {
    openWriteRequestReview();
    await flush();
    expect(items()[0].getAttribute('aria-current')).toBe('true');
    waiting = [requestOf(B)]; // approved elsewhere, expired or withdrawn
    for (const fn of chip.listeners) fn();
    await flush();

    expect(items().map((b) => [b.dataset.request, b.getAttribute('aria-current')])).toEqual([
      [B, 'false'],
    ]);
    expect(detail().querySelector('.wa-card')).toBeNull();
    expect(detail().textContent).toContain(CHOOSE_SENTENCE);
    expect(detail().textContent).toContain(GONE_SENTENCE);
    expect(approveBtn().disabled).toBe(true);
    expect(declineBtn().disabled).toBe(true);
    expect(chip.calls.some((c) => c.path === `${BASE}/requests/${B}`)).toBe(false);

    items()[0].click();
    await flush();
    expect(detail().querySelector('.wa-card')?.getAttribute('data-request')).toBe(B);
    expect(approveBtn().disabled).toBe(false);
  });

  test('a re-read that fails keeps the list under a notice', async () => {
    openWriteRequestReview();
    await flush();
    const answer = chip.answer;
    chip.answer = (path, method, json) => {
      if (method === 'GET' && path === BASE) throw new Error('The server did not answer.');
      return answer(path, method, json);
    };
    for (const fn of chip.listeners) fn();
    await flush();

    const notice = /** @type {HTMLElement} */ (document.querySelector('.wa-review-list-problem'));
    expect(notice.textContent).toBe(`${STALE_LIST_SENTENCE} The server did not answer.`);
    expect(notice.getAttribute('role')).toBe('status');
    expect(items().map((b) => b.dataset.request)).toEqual([A, B]);
    expect(detail().querySelector('.wa-card')?.getAttribute('data-request')).toBe(A);

    chip.answer = answer;
    for (const fn of chip.listeners) fn();
    await flush();
    expect(document.querySelector('.wa-review-list-problem')).toBeNull();
    expect(items()).toHaveLength(2);
  });

  test('with none waiting it says so and answers nothing', async () => {
    waiting = [];
    openWriteRequestReview();
    await flush();
    expect(items()).toHaveLength(0);
    expect(detail().textContent).toContain(NONE_WAITING_SENTENCE);
    expect(approveBtn().disabled).toBe(true);
    expect(declineBtn().disabled).toBe(true);
  });

  test('a chip read while it is open reads the listing again', async () => {
    openWriteRequestReview();
    await flush();
    const read = listings().length;
    waiting = [requestOf(A), requestOf(B), requestOf('d'.repeat(32))];
    for (const fn of chip.listeners) fn();
    await flush();
    expect(listings().length).toBe(read + 1);
    expect(items()).toHaveLength(3);
  });
});

describe('the answers', () => {
  test('Approve posts the selected request and the view of its card, then selects nothing', async () => {
    openWriteRequestReview();
    await flush();
    approveBtn().click();
    expect(approveBtn().textContent).toBe(APPROVING_SENTENCE);
    expect(approveBtn().disabled).toBe(true);
    waiting = [requestOf(B)];
    await flush();

    expect(posted()).toEqual([
      { path: BASE, method: 'POST', json: { request_id: A, view_id: 'v-a', session_id: 'sess' } },
    ]);
    expect(status().dataset.tone).toBe('done');
    expect(status().textContent).toContain('Approved run-42');
    expect(chip.refetch).toHaveBeenCalled();
    expect(items().map((b) => [b.dataset.request, b.getAttribute('aria-current')])).toEqual([
      [B, 'false'],
    ]);
    expect(detail().querySelector('.wa-card')).toBeNull();
    expect(detail().textContent).toContain(CHOOSE_SENTENCE);
    expect(detail().textContent).toContain('Approved run-42');
    expect(approveBtn().disabled).toBe(true);
    expect(declineBtn().disabled).toBe(true);

    items()[0].click();
    await flush();
    expect(detail().querySelector('.wa-card')?.getAttribute('data-request')).toBe(B);
    expect(approveBtn().disabled).toBe(false);
  });

  test("a refused approval shows the route's sentence and keeps the request", async () => {
    posts[BASE] = [
      new chip.TargetRequestError('HTTP 409', 409, {
        reason: 'auth_overlap',
        phrase: 'Another program holds SR:A.',
      }),
    ];
    openWriteRequestReview();
    await flush();
    approveBtn().click();
    await flush();

    expect(status().dataset.tone).toBe('refused');
    expect(status().textContent).toBe('Another program holds SR:A.');
    expect(status().hidden).toBe(false);
    expect(items().map((b) => b.dataset.request)).toEqual([A, B]);
    expect(approveBtn().disabled).toBe(false);
  });

  test.each(['stopped_since', 'request_changed'])(
    'an approval refused %s selects nothing until its request is read again',
    async (reason) => {
      const phrase = 'This card is out of date. Select the request again to review it.';
      posts[BASE] = [new chip.TargetRequestError('HTTP 409', 409, { reason, phrase })];
      openWriteRequestReview();
      await flush();
      cards[A] = cardOf(A, { view_id: 'v-new' });
      approveBtn().click();
      await flush();
      // The second half of a double click finds nothing to approve.
      approveBtn().click();
      await flush();
      expect(posted()).toHaveLength(1);
      expect(detail().textContent).toContain(phrase);
      expect(approveBtn().disabled).toBe(true);

      items()[0].click();
      await flush();
      approveBtn().click();
      await flush();
      expect(posted()[1].json.view_id).toBe('v-new');
    }
  );

  test('Approve stays off on a card the server refuses, which says why', async () => {
    cards[A] = cardOf(A, {
      approvable: false,
      refusal: { reason: 'tier_caps', ceiling: 'never' },
    });
    openWriteRequestReview();
    await flush();
    expect(approveBtn().disabled).toBe(true);
    expect(detail().querySelector('.wa-refusal')?.textContent).toContain('(never)');
    // Declining allows nothing: it stays offered.
    expect(declineBtn().disabled).toBe(false);
  });

  test('Decline posts to the request’s decline route, then selects nothing', async () => {
    openWriteRequestReview();
    await flush();
    waiting = [requestOf(B)];
    declineBtn().click();
    await flush();

    expect(posted()).toEqual([
      { path: `${BASE}/requests/${A}/decline`, method: 'POST', json: { session_id: 'sess' } },
    ]);
    expect(status().textContent).toContain('Declined run-42');
    expect(items().map((b) => [b.dataset.request, b.getAttribute('aria-current')])).toEqual([
      [B, 'false'],
    ]);
    expect(detail().textContent).toContain(CHOOSE_SENTENCE);
    expect(declineBtn().disabled).toBe(true);
  });

  test('a refused decline says why', async () => {
    posts[`${BASE}/requests/${A}/decline`] = [
      new chip.TargetRequestError('HTTP 409', 409, { reason: 'already_answered' }),
    ];
    openWriteRequestReview();
    await flush();
    declineBtn().click();
    await flush();
    expect(status().dataset.tone).toBe('refused');
    expect(status().textContent).toBe('This request has an answer already.');
  });

  test.each([
    ['Approve', approveBtn, 'Approved run-42'],
    ['Decline', declineBtn, 'Declined run-42'],
  ])('%s on the last waiting request closes it and says so at the row', async (_n, btn, said) => {
    document.body.insertAdjacentHTML(
      'beforeend',
      '<span class="ctc-anchor"><button id="chip" type="button">Virtual</button></span>'
    );
    waiting = [requestOf(A)];
    openWriteRequestReview();
    await flush();
    waiting = [];
    btn().click();
    await flush();

    expect(isReviewOpen()).toBe(false);
    expect(document.querySelector('.ctc-anchor .osprey-toast')?.textContent).toBe(said);
  });

  test('a refused answer to the only request keeps it open', async () => {
    posts[BASE] = [
      new chip.TargetRequestError('HTTP 409', 409, {
        reason: 'auth_overlap',
        phrase: 'Another program holds SR:A.',
      }),
    ];
    waiting = [requestOf(A)];
    openWriteRequestReview();
    await flush();
    approveBtn().click();
    await flush();

    expect(isReviewOpen()).toBe(true);
    expect(status().textContent).toBe('Another program holds SR:A.');
  });

  test('the only request leaving by itself keeps it open, saying none waits', async () => {
    waiting = [requestOf(A)];
    openWriteRequestReview();
    await flush();
    waiting = [];
    chip.listeners.forEach((fn) => fn());
    await flush();

    expect(isReviewOpen()).toBe(true);
    expect(detail().textContent).toContain(GONE_SENTENCE);
  });

  test('with no session read, the answer names none', async () => {
    chip.state = null;
    openWriteRequestReview();
    await flush();
    declineBtn().click();
    await flush();
    expect(posted()[0].json).toEqual({});
  });
});

describe('open and close', () => {
  test('no button has focus when it opens; Escape closes it and gives focus back', async () => {
    const opener = /** @type {HTMLButtonElement} */ (document.getElementById('opener'));
    opener.focus();
    openWriteRequestReview();
    await flush();
    expect(document.activeElement).toBe(dialog());

    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
    expect(isReviewOpen()).toBe(false);
    expect(document.querySelector('.wa-review-overlay')?.getAttribute('data-closing')).toBe('1');
    expect(document.activeElement).toBe(opener);
  });

  test('Close closes it, and an answer still out lands nowhere', async () => {
    /** @type {(v: any) => void} */
    let release = () => {};
    posts[BASE] = [];
    const answer = chip.answer;
    chip.answer = (path, method, json) =>
      method === 'POST'
        ? new Promise((resolve) => {
            release = resolve;
          })
        : answer(path, method, json);
    openWriteRequestReview();
    await flush();
    approveBtn().click();
    /** @type {HTMLButtonElement} */ (document.querySelector('.wa-review-close')).click();
    expect(isReviewOpen()).toBe(false);
    release({});
    await flush();
    expect(chip.refetch).not.toHaveBeenCalled();
  });

  test('opening it again naming another request keeps the one on screen', async () => {
    openWriteRequestReview();
    await flush();
    openWriteRequestReview(B);
    await flush();
    expect(document.querySelectorAll('.wa-review-dialog')).toHaveLength(1);
    expect(items().map((b) => b.getAttribute('aria-current'))).toEqual(['true', 'false']);
    expect(detail().querySelector('.wa-card')?.getAttribute('data-request')).toBe(A);
  });

  test('opening it again naming a request selects it while none is selected', async () => {
    openWriteRequestReview();
    await flush();
    declineBtn().click();
    await flush();
    openWriteRequestReview(B);
    await flush();
    expect(detail().querySelector('.wa-card')?.getAttribute('data-request')).toBe(B);
  });
});

describe('the panels’ message', () => {
  /**
   * @param {unknown} data
   * @param {{origin?: string, source?: any}} [from]
   */
  function post(data, { origin = window.location.origin, source = panelFrame.contentWindow } = {}) {
    window.dispatchEvent(new MessageEvent('message', { data, origin, source }));
  }

  test('a panel frame at this origin opens it on the request it names', async () => {
    post({ type: REVIEW_MESSAGE, request_id: B });
    await flush();
    expect(isReviewOpen()).toBe(true);
    expect(items()[1].getAttribute('aria-current')).toBe('true');
  });

  test('with no request id it opens on the first', async () => {
    post({ type: REVIEW_MESSAGE });
    await flush();
    expect(isReviewOpen()).toBe(true);
    expect(items()[0].getAttribute('aria-current')).toBe('true');
  });

  test('a message for another request leaves the one on screen selected', async () => {
    post({ type: REVIEW_MESSAGE, request_id: A });
    await flush();
    post({ type: REVIEW_MESSAGE, request_id: B });
    await flush();
    expect(document.querySelectorAll('.wa-review-dialog')).toHaveLength(1);
    expect(items().map((b) => b.getAttribute('aria-current'))).toEqual(['true', 'false']);
    expect(detail().querySelector('.wa-card')?.getAttribute('data-request')).toBe(A);
    expect(chip.calls.some((c) => c.path === `${BASE}/requests/${B}`)).toBe(false);
  });

  test('another origin is not heard', async () => {
    post({ type: REVIEW_MESSAGE, request_id: A }, { origin: 'https://elsewhere.example' });
    post({ type: REVIEW_MESSAGE, request_id: A }, { origin: 'null' });
    await flush();
    expect(isReviewOpen()).toBe(false);
  });

  test('a window that is no panel frame is not heard', async () => {
    post({ type: REVIEW_MESSAGE, request_id: A }, { source: window });
    post({ type: REVIEW_MESSAGE, request_id: A }, { source: null });
    await flush();
    expect(isReviewOpen()).toBe(false);
  });

  test.each([['../../etc'], ['A'.repeat(32)], [42], [{}]])(
    'a request id that is not an id is not heard (%s)',
    async (requestId) => {
      post({ type: REVIEW_MESSAGE, request_id: requestId });
      await flush();
      expect(isReviewOpen()).toBe(false);
    }
  );

  test('another message type is not this one', async () => {
    post({ type: 'osprey:navigate', request_id: A });
    await flush();
    expect(isReviewOpen()).toBe(false);
  });
});
