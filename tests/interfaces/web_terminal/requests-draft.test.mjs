/**
 * Unit tests for the Requests dialog's Draft with agent panel
 * (`requests-draft.js`), alone and inside the dialog.
 *
 * happy-dom environment (vitest.config.js):
 *   npx vitest run tests/interfaces/web_terminal/requests-draft.test.mjs
 *
 * The fake client answers `draft` and `issue` in the route shapes
 * (`{title, body, labels, duplicate_of}`; the standing request with `issue`
 * set and `posted` null) or with the failure frames the transport builds.
 */

import { test, expect, describe, afterEach, vi } from 'vitest';

import { REASON_LINES } from '../../../src/osprey/interfaces/web_terminal/static/js/requests-client.js';
import {
  DRAFTING,
  DUPLICATE_PREFIX,
  POSTING,
  POSTING_WHEN,
  POST_LATE,
  SAY_DRAFTING,
  createDraftPanel,
  labelsOf,
  postingLine,
} from '../../../src/osprey/interfaces/web_terminal/static/js/requests-draft.js';
import { openRequestsDialog } from '../../../src/osprey/interfaces/web_terminal/static/js/requests-dialog.js';
import { qs } from '../_support/dom.mjs';

const NOW = new Date('2026-12-03T12:00:00Z');

/** @param {object} over */
function request(over = {}) {
  return {
    id: 'sp:bob:e1',
    kind: 'access',
    title: 'Logbook panel for login bob',
    text: 'I am on owl shift this week.',
    sender: 'bob',
    filed_at: '2026-12-03T11:00:00Z',
    origin: 'form',
    facts: {},
    state: 'open',
    cause: null,
    closed_by: null,
    closed_at: null,
    close_text: null,
    checkable: null,
    session_attached: false,
    thread: [],
    issue: null,
    posted: null,
    change: null,
    unread: false,
    ...over,
  };
}

/** @param {any[]} requests @param {object} over */
function listing(requests, over = {}) {
  return {
    requests,
    caller: 'alice',
    caller_is_person: true,
    caller_is_receiver: true,
    receiver_posture: 'present',
    tracker_configured: true,
    ...over,
  };
}

/** @param {any} data */
const ok = (data) => ({ ok: true, status: 200, data });

/** @param {number} status @param {string} reason @param {any} [standing] */
const refused = (status, reason, standing = null) => ({
  ok: false,
  status,
  reason,
  message: REASON_LINES[reason] ?? reason,
  request: standing,
});

const DRAFT = {
  title: 'Grant the logbook panel to bob',
  body: 'bob asks for the logbook panel.',
  labels: ['access', 'logbook'],
  duplicate_of: null,
};

/** A promise with its resolve handed out. */
function deferred() {
  /** @type {(value: any) => void} */
  let resolve = () => {};
  /** @type {Promise<any>} */
  const promise = new Promise((r) => {
    resolve = r;
  });
  return { promise, resolve };
}

/** The signal the first draft was sent with. @param {any} client */
const signalOf = (client) => client.draft.mock.calls[0][2].signal;

/** Let every pending promise and its follow-ups run. */
async function settle() {
  for (let i = 0; i < 6; i += 1) await new Promise((resolve) => setTimeout(resolve, 0));
}

/** @param {HTMLElement} root @param {string} kind */
function btn(root, kind) {
  return qs(root, `[data-draft="${kind}"]`, HTMLButtonElement);
}

/** @param {HTMLElement} root @param {string} name */
function input(root, name) {
  const node = root.querySelector(`[data-draft-field="${name}"]`);
  if (!(node instanceof HTMLInputElement || node instanceof HTMLTextAreaElement)) {
    throw new Error(`no field ${name}`);
  }
  return node;
}

/** @param {HTMLInputElement | HTMLTextAreaElement} node @param {string} value */
function type(node, value) {
  node.value = value;
  node.dispatchEvent(new Event('input'));
}

/**
 * The panel alone, drawn into a host that redraws on request.
 *
 * @param {any} client
 * @param {Record<string, any>} [req]
 */
function standalone(client, req = request()) {
  const host = document.createElement('div');
  document.body.append(host);
  const onIssue = vi.fn(async () => {});
  const panel = createDraftPanel({
    client,
    redraw: () => host.replaceChildren(panel.render(req)),
    onIssue,
  });
  host.append(panel.render(req));
  return { host, panel, onIssue };
}

afterEach(() => {
  for (const d of opened.splice(0)) d.close();
  document.body.replaceChildren();
});

describe('the panel alone', () => {
  test('Draft sends the trimmed instructions with a signal and shows the busy state', async () => {
    const pending = deferred();
    const client = { draft: vi.fn(() => pending.promise), issue: vi.fn() };
    const { host } = standalone(client);
    type(input(host, 'note'), '  stress the owl shift  ');
    btn(host, 'draft').click();
    expect(client.draft).toHaveBeenCalledTimes(1);
    const [id, note, opts] = /** @type {any[]} */ (client.draft.mock.calls[0]);
    expect(id).toBe('sp:bob:e1');
    expect(note).toBe('  stress the owl shift  ');
    expect(opts.signal).toBeInstanceOf(AbortSignal);
    const busy = btn(host, 'draft');
    expect(busy.disabled).toBe(true);
    expect(busy.textContent).toBe(DRAFTING);
    expect(busy.getAttribute('aria-busy')).toBe('true');
    expect(host.textContent).toContain(SAY_DRAFTING);
    // The instructions survive the redraw.
    expect(input(host, 'note').value).toBe('  stress the owl shift  ');
    pending.resolve(ok(DRAFT));
    await settle();
    expect(input(host, 'title').value).toBe(DRAFT.title);
    expect(input(host, 'body').value).toBe(DRAFT.body);
    expect(input(host, 'labels').value).toBe('access, logbook');
    expect(btn(host, 'confirm').disabled).toBe(false);
    expect(btn(host, 'again').textContent).toBe('Draft again');
    expect(btn(host, 'discard').disabled).toBe(false);
  });

  test('Confirm sends the edited fields, never the originals', async () => {
    const client = {
      draft: vi.fn(async () => ok(DRAFT)),
      issue: vi.fn(async () => ok(request({ issue: { title: 'x' } }))),
    };
    const { host, onIssue } = standalone(client);
    btn(host, 'draft').click();
    await settle();
    type(input(host, 'title'), '  Edited title ');
    type(input(host, 'body'), 'Edited body');
    type(input(host, 'labels'), 'one, , two ,');
    btn(host, 'confirm').click();
    await settle();
    expect(client.issue).toHaveBeenCalledWith('sp:bob:e1', {
      title: 'Edited title',
      body: 'Edited body',
      labels: ['one', 'two'],
    });
    expect(onIssue).toHaveBeenCalledTimes(1);
  });

  test('an empty title is refused without a send', async () => {
    const client = { draft: vi.fn(async () => ok(DRAFT)), issue: vi.fn() };
    const { host } = standalone(client);
    btn(host, 'draft').click();
    await settle();
    type(input(host, 'title'), '   ');
    btn(host, 'confirm').click();
    await settle();
    expect(client.issue).not.toHaveBeenCalled();
    expect(host.textContent).toContain(REASON_LINES.title_required);
  });

  test('Discard sends nothing and drops a pending draft', async () => {
    const pending = deferred();
    const client = { draft: vi.fn(() => pending.promise), issue: vi.fn() };
    const { host, onIssue } = standalone(client);
    btn(host, 'draft').click();
    const signal = signalOf(client);
    btn(host, 'discard').click();
    expect(signal.aborted).toBe(true);
    pending.resolve(ok(DRAFT));
    await settle();
    expect(host.querySelector('[data-draft-field="title"]')).toBeNull();
    expect(btn(host, 'draft').disabled).toBe(false);
    expect(client.draft).toHaveBeenCalledTimes(1);
    expect(client.issue).not.toHaveBeenCalled();
    expect(onIssue).not.toHaveBeenCalled();
  });

  test('Discard of a shown draft forgets it and sends nothing', async () => {
    const client = { draft: vi.fn(async () => ok(DRAFT)), issue: vi.fn() };
    const { host } = standalone(client);
    btn(host, 'draft').click();
    await settle();
    btn(host, 'discard').click();
    expect(host.querySelector('[data-draft-field="title"]')).toBeNull();
    expect(client.issue).not.toHaveBeenCalled();
    expect(client.draft).toHaveBeenCalledTimes(1);
  });

  test('Draft again: only the newest answer lands', async () => {
    const first = deferred();
    const second = deferred();
    const client = {
      draft: vi.fn().mockReturnValueOnce(first.promise).mockReturnValueOnce(second.promise),
      issue: vi.fn(),
    };
    const { host } = standalone(client);
    btn(host, 'draft').click();
    // Stop waiting, then ask again: the first answer is stale.
    btn(host, 'discard').click();
    btn(host, 'draft').click();
    second.resolve(ok({ ...DRAFT, title: 'Second' }));
    await settle();
    first.resolve(ok({ ...DRAFT, title: 'First' }));
    await settle();
    expect(input(host, 'title').value).toBe('Second');
  });

  test('Draft again from a shown draft replaces it', async () => {
    const client = {
      draft: vi
        .fn()
        .mockResolvedValueOnce(ok(DRAFT))
        .mockResolvedValueOnce(ok({ ...DRAFT, title: 'Redrafted' })),
      issue: vi.fn(),
    };
    const { host } = standalone(client);
    btn(host, 'draft').click();
    await settle();
    btn(host, 'again').click();
    await settle();
    expect(client.draft).toHaveBeenCalledTimes(2);
    expect(input(host, 'title').value).toBe('Redrafted');
  });

  test.each(['model_failed', 'unparsable', 'timeout', 'record_unavailable'])(
    'a 503 %s shows its line and keeps what was on screen',
    async (reason) => {
      const client = {
        draft: vi.fn().mockResolvedValueOnce(ok(DRAFT)).mockResolvedValueOnce(refused(503, reason)),
        issue: vi.fn(),
      };
      const { host, onIssue } = standalone(client);
      btn(host, 'draft').click();
      await settle();
      btn(host, 'again').click();
      await settle();
      expect(host.textContent).toContain(REASON_LINES[reason]);
      expect(input(host, 'title').value).toBe(DRAFT.title);
      expect(onIssue).not.toHaveBeenCalled();
      expect(client.issue).not.toHaveBeenCalled();
    }
  );

  test('the possible duplicate is a link; a non-http one is not drawn', async () => {
    const url = 'https://tracker.example/issues/7';
    const client = {
      draft: vi
        .fn()
        .mockResolvedValueOnce(ok({ ...DRAFT, duplicate_of: url }))
        .mockResolvedValueOnce(ok({ ...DRAFT, duplicate_of: 'javascript:alert(1)' })),
      issue: vi.fn(),
    };
    const { host } = standalone(client);
    btn(host, 'draft').click();
    await settle();
    const line = qs(host, '.rq-draft-duplicate');
    expect(line.textContent).toBe(`${DUPLICATE_PREFIX}${url}`);
    const link = qs(line, 'a', HTMLAnchorElement);
    expect(link.getAttribute('href')).toBe(url);
    expect(link.rel).toBe('noopener noreferrer');
    btn(host, 'again').click();
    await settle();
    expect(host.querySelector('.rq-draft-duplicate')).toBeNull();
  });

  test('a refused Confirm shows its line and keeps the edits', async () => {
    const client = {
      draft: vi.fn(async () => ok(DRAFT)),
      issue: vi.fn(async () => refused(409, 'has_issue')),
    };
    const { host, onIssue } = standalone(client);
    btn(host, 'draft').click();
    await settle();
    type(input(host, 'title'), 'Kept');
    btn(host, 'confirm').click();
    await settle();
    expect(host.textContent).toContain(REASON_LINES.has_issue);
    expect(input(host, 'title').value).toBe('Kept');
    expect(onIssue).not.toHaveBeenCalled();
  });

  test('dropAll retires a pending draft', async () => {
    const pending = deferred();
    const client = { draft: vi.fn(() => pending.promise), issue: vi.fn() };
    const { host, panel } = standalone(client);
    btn(host, 'draft').click();
    panel.dropAll();
    expect(signalOf(client).aborted).toBe(true);
    pending.resolve(ok(DRAFT));
    await settle();
    expect(host.querySelector('[data-draft-field="title"]')).toBeNull();
  });

  test('labelsOf splits on commas and drops blanks', () => {
    expect(labelsOf(' a, b ,,c ')).toEqual(['a', 'b', 'c']);
    expect(labelsOf('')).toEqual([]);
  });

  test('postingLine shows only between Confirm and the posted answer', () => {
    expect(postingLine(request())).toEqual([]);
    const line = postingLine(request({ issue: { title: 't' }, posted: null }));
    expect(line.map((n) => n.textContent)).toEqual([POSTING, POSTING_WHEN]);
    // Past the dialog's wait, one line says the link did not arrive.
    const late = postingLine(request({ issue: { title: 't' }, posted: null }), true);
    expect(late.map((n) => n.textContent)).toEqual([POST_LATE]);
    expect(postingLine(request({ issue: { title: 't' }, posted: { url: 'https://x/1' } }))).toEqual(
      []
    );
  });
});

// ---------------------------------------------------------------------------
// Inside the dialog
// ---------------------------------------------------------------------------

/** @type {Array<{close: () => boolean}>} */
const opened = [];

/**
 * @param {any[]} answers list answers, in turn (the last repeats)
 * @param {object} [over] extra client methods
 */
function dialogClient(answers, over = {}) {
  let at = 0;
  const last = () => answers[Math.min(Math.max(at - 1, 0), answers.length - 1)];
  return {
    list: vi.fn(async () => {
      const answer = answers[Math.min(at, answers.length - 1)];
      at += 1;
      return ok(answer);
    }),
    get: vi.fn(async (id) => ok(last().requests.find((/** @type {any} */ r) => r.id === id))),
    session: vi.fn(async () => ok({ turns: [], truncated: false, steps: 0 })),
    reply: vi.fn(),
    close: vi.fn(),
    withdraw: vi.fn(),
    seen: vi.fn(async () => ok({ ok: true })),
    draft: vi.fn(async () => ok(DRAFT)),
    issue: vi.fn(),
    ...over,
  };
}

/** @param {any} client @param {string} id */
async function openOn(client, id = 'sp:bob:e1') {
  const dialog = openRequestsDialog({ client, login: 'alice', now: () => NOW, select: id });
  opened.push(dialog);
  await settle();
  return dialog;
}

/** @param {any} dialog */
function detail(dialog) {
  return qs(dialog.api.dialog, '.osprey-detail-body');
}

describe('inside the dialog', () => {
  test('a receiver with a tracker sees the panel in the body, not in the foot', async () => {
    const client = dialogClient([listing([request()])]);
    const dialog = await openOn(client);
    const body = detail(dialog);
    expect(body.querySelector('.rq-draft')).not.toBeNull();
    const foot = qs(dialog.api.dialog, '.osprey-detail-foot');
    expect(foot.querySelector('[data-draft]')).toBeNull();
  });

  test.each([
    ['no tracker', [request()], { tracker_configured: false }],
    ['not a receiver', [request()], { caller_is_receiver: false }],
    ['a live issue', [request({ issue: { title: 't', by: 'alice' } })], {}],
    ['a closed request', [request({ state: 'closed', closed_at: '2026-12-03T11:30:00Z' })], {}],
  ])('no panel with %s', async (_name, requests, over) => {
    const client = dialogClient([listing(requests, over)]);
    const dialog = await openOn(client);
    expect(detail(dialog).querySelector('.rq-draft')).toBeNull();
  });

  test('Confirm posts, the panel goes, and the thread says Posting… until posted', async () => {
    const confirmed = request({ issue: { title: 'Edited', by: 'alice' }, posted: null });
    const posted = { ...confirmed, posted: { url: 'https://tracker.example/issues/9' } };
    const client = dialogClient([listing([request()]), listing([confirmed]), listing([posted])], {
      issue: vi.fn(async () => ok(confirmed)),
    });
    const dialog = await openOn(client);
    btn(detail(dialog), 'draft').click();
    await settle();
    type(input(detail(dialog), 'title'), 'Edited');
    btn(detail(dialog), 'confirm').click();
    await settle();
    expect(client.issue).toHaveBeenCalledWith('sp:bob:e1', {
      title: 'Edited',
      body: DRAFT.body,
      labels: DRAFT.labels,
    });
    expect(detail(dialog).querySelector('.rq-draft')).toBeNull();
    expect(qs(detail(dialog), '.rq-thread').textContent).toContain(POSTING);
    await dialog.reload();
    await settle();
    expect(detail(dialog).textContent).not.toContain(POSTING);
    expect(qs(detail(dialog), '.rq-issue a', HTMLAnchorElement).getAttribute('href')).toBe(
      'https://tracker.example/issues/9'
    );
  });

  test('a 503 draft leaves the thread unchanged', async () => {
    const client = dialogClient([listing([request({ thread: [] })])], {
      draft: vi.fn(async () => refused(503, 'model_failed')),
    });
    const dialog = await openOn(client);
    const before = qs(detail(dialog), '.rq-thread').innerHTML;
    const listed = client.list.mock.calls.length;
    btn(detail(dialog), 'draft').click();
    await settle();
    expect(qs(detail(dialog), '.rq-draft').textContent).toContain(REASON_LINES.model_failed);
    expect(qs(detail(dialog), '.rq-thread').innerHTML).toBe(before);
    expect(detail(dialog).querySelector('.rq-issue')).toBeNull();
    expect(client.list.mock.calls.length).toBe(listed);
  });

  test('a permanent posting failure shows the error and offers Draft again', async () => {
    const failed = request({
      issue: { title: 't', by: 'alice' },
      posted: { error: 'label does not exist', permanent: true },
    });
    const client = dialogClient([listing([failed])]);
    const dialog = await openOn(client);
    const issue = qs(detail(dialog), '.rq-issue');
    expect(issue.classList.contains('failed')).toBe(true);
    expect(issue.textContent).toContain('label does not exist');
    expect(btn(detail(dialog), 'again').textContent).toBe('Draft again');
    expect(detail(dialog).textContent).not.toContain(POSTING);
  });

  test('a lost Confirm redraws from the standing request and says so', async () => {
    const standing = request({
      state: 'closed',
      cause: 'closed',
      closed_by: 'carol',
      closed_at: '2026-12-03T11:30:00Z',
      close_text: 'done',
    });
    const client = dialogClient([listing([request()]), listing([standing])], {
      issue: vi.fn(async () => refused(409, 'already_answered', standing)),
    });
    const dialog = await openOn(client);
    btn(detail(dialog), 'draft').click();
    await settle();
    btn(detail(dialog), 'confirm').click();
    await settle();
    expect(detail(dialog).querySelector('.rq-draft')).toBeNull();
    const foot = qs(dialog.api.dialog, '.osprey-detail-foot');
    expect(foot.textContent).toContain('Already answered');
  });

  test('closing the dialog drops a pending draft', async () => {
    const pending = deferred();
    const client = dialogClient([listing([request()])], {
      draft: vi.fn(() => pending.promise),
    });
    const dialog = await openOn(client);
    btn(detail(dialog), 'draft').click();
    const signal = signalOf(client);
    dialog.close();
    expect(signal.aborted).toBe(true);
    pending.resolve(ok(DRAFT));
    await settle();
  });

  test('the draft survives a redraw of the detail', async () => {
    const client = dialogClient([listing([request()])]);
    const dialog = await openOn(client);
    btn(detail(dialog), 'draft').click();
    await settle();
    type(input(detail(dialog), 'body'), 'Typed body');
    await dialog.reload();
    await settle();
    expect(input(detail(dialog), 'body').value).toBe('Typed body');
  });
});
