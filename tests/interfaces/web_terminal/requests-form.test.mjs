/**
 * Unit tests for the Requests filing form (`requests-form.js`) and its place
 * in the Requests dialog (`requests-dialog.js`).
 *
 * happy-dom environment (vitest.config.js):
 *   npx vitest run tests/interfaces/web_terminal/requests-form.test.mjs
 *
 * The dialog is driven with a fake client whose answers are the route shapes:
 * the list answer, and `POST /api/terminal/requests` answering
 * `{request, duplicate}` or a failure.
 */

import { test, expect, describe, afterEach, vi } from 'vitest';

import { REQUESTS_PATH } from '../../../src/osprey/interfaces/web_terminal/static/js/requests-client.js';
import {
  FORM_KINDS,
  NOTHING_ATTACHED,
  PROBLEM_ALWAYS,
  PROBLEM_CONTEXT_HINT,
  PROBLEM_NOT_A_REQUEST,
  PROBLEM_NO_SESSION,
  SAY_PROBLEM,
  SAY_DUPLICATE,
  SAY_GOES_TO_RECEIVERS,
  SAY_NO_RECEIVER,
  SAY_NOTICE_GOES,
  fileProblem,
  fileRequest,
  formBody,
  formState,
  openRequestForm,
  problemSend,
  setProblemContextSource,
} from '../../../src/osprey/interfaces/web_terminal/static/js/requests-form.js';
import {
  activeRequestsDialog,
  openRequestsDialog,
} from '../../../src/osprey/interfaces/web_terminal/static/js/requests-dialog.js';
import { qs } from '../_support/dom.mjs';

const NOW = new Date('2026-12-03T12:00:00Z');

/** @param {object} over */
function request(over = {}) {
  return {
    id: 'sp:alice:e1',
    kind: 'access',
    title: 'Logbook panel for login alice',
    text: '',
    sender: 'alice',
    filed_at: '2026-12-03T11:00:00Z',
    origin: 'form',
    facts: {},
    state: 'waiting',
    thread: [],
    mirror: null,
    unread: false,
    ...over,
  };
}

/** @param {any[]} requests @param {object} over */
function listing(requests = [], over = {}) {
  return {
    requests,
    caller: 'alice',
    caller_is_person: true,
    caller_is_receiver: false,
    receiver_posture: 'present',
    mirror_tracker: null,
    ...over,
  };
}

/** @param {any} data */
const ok = (data) => ({ ok: true, status: 200, data });

const UNAVAILABLE = {
  ok: false,
  status: 503,
  reason: 'record_unavailable',
  message: 'The record cannot be reached. Nothing was sent. Try again shortly.',
  request: null,
};

/**
 * A fake client: `list` answers from `lists` in turn (the last repeats),
 * `file` from `files` in turn.
 *
 * @param {any[]} lists
 * @param {any[]} [files]
 * @returns {any}
 */
function fakeClient(lists, files = []) {
  let at = 0;
  let sent = 0;
  return {
    list: vi.fn(async () => ok(lists[Math.min(at++, lists.length - 1)])),
    get: vi.fn(async (/** @type {string} */ id) => {
      const answer = lists[Math.min(Math.max(at - 1, 0), lists.length - 1)];
      return ok({ ...answer.requests.find((/** @type {any} */ r) => r.id === id), context: null });
    }),
    file: vi.fn(async () => files[Math.min(sent++, files.length - 1)]),
    fileProblem: vi.fn(async () => files[Math.min(sent++, files.length - 1)]),
    reply: vi.fn(),
    decide: vi.fn(),
    live: vi.fn(),
    withdraw: vi.fn(),
    seen: vi.fn(async () => ok({ ok: true })),
  };
}

async function settle() {
  for (let i = 0; i < 6; i += 1) await new Promise((resolve) => setTimeout(resolve, 0));
}

/** @type {Array<{close: () => boolean}>} */
let opened = [];

/** @param {any} client @param {object} [extra] */
async function open(client, extra = {}) {
  const dialog = openRequestsDialog({ client, login: 'alice', now: () => NOW, ...extra });
  opened.push(dialog);
  await settle();
  return dialog;
}

/** @param {any} dialog */
const root = (dialog) => dialog.api.dialog;

/** @param {any} dialog @param {string} what */
function head(dialog, what) {
  return qs(root(dialog), `[data-do="${what}"]`, HTMLButtonElement);
}

/** @param {any} dialog */
const say = (dialog) => qs(root(dialog), '.osprey-detail-foot .rq-say').textContent;

/** @param {any} dialog */
const titleField = (dialog) => qs(root(dialog), '.rq-form-title', HTMLInputElement);

/** @param {any} dialog */
const textField = (dialog) => qs(root(dialog), '.rq-form-text', HTMLTextAreaElement);

/** @param {any} dialog @param {string} title @param {string} [text] */
function typeIn(dialog, title, text) {
  const t = titleField(dialog);
  t.value = title;
  t.dispatchEvent(new Event('input'));
  if (text !== undefined) {
    const x = textField(dialog);
    x.value = text;
    x.dispatchEvent(new Event('input'));
  }
}

/** @param {any} dialog */
async function send(dialog) {
  qs(root(dialog), '.osprey-detail-foot [data-action="send"]').click();
  await settle();
}

/** @param {any} dialog */
function facts(dialog) {
  const list = root(dialog).querySelector('.rq-sent .rq-facts');
  if (!list) return {};
  /** @type {Record<string, string>} */
  const out = {};
  const terms = list.querySelectorAll('dt');
  const values = list.querySelectorAll('dd');
  terms.forEach((/** @type {Element} */ dt, /** @type {number} */ i) => {
    out[dt.textContent ?? ''] = values[i].textContent ?? '';
  });
  return out;
}

afterEach(() => {
  setProblemContextSource({});
  for (const dialog of opened) dialog.close();
  opened = [];
  document.body.replaceChildren();
});

describe('the dialog head', () => {
  test('a person gets New request and no New notice', async () => {
    const dialog = await open(fakeClient([listing()]));
    expect(head(dialog, 'new-request').hidden).toBe(false);
    expect(head(dialog, 'new-notice').hidden).toBe(true);
  });

  test('a receiver gets both New request and New notice (D18)', async () => {
    const dialog = await open(fakeClient([listing([], { caller_is_receiver: true })]));
    expect(head(dialog, 'new-request').hidden).toBe(false);
    expect(head(dialog, 'new-notice').hidden).toBe(false);
  });

  test('New request opens the form in place of the selected request', async () => {
    const dialog = await open(fakeClient([listing([request()])]));
    dialog.api.select('sp:alice:e1');
    await settle();
    head(dialog, 'new-request').click();
    await settle();
    expect(dialog.api.selected()).toBeNull();
    expect(qs(root(dialog), '.rq-detail-title').textContent).toBe('New request');
    const kinds = Array.from(root(dialog).querySelectorAll('.rq-kind')).map(
      (b) => /** @type {HTMLElement} */ (b).dataset.kind
    );
    expect(kinds).toEqual(FORM_KINDS);
  });

  test('selecting a row closes the form', async () => {
    const dialog = await open(fakeClient([listing([request()])]));
    head(dialog, 'new-request').click();
    await settle();
    dialog.api.select('sp:alice:e1');
    await settle();
    expect(root(dialog).querySelector('.rq-form')).toBeNull();
  });

  test('Cancel closes the form', async () => {
    const dialog = await open(fakeClient([listing()]));
    head(dialog, 'new-request').click();
    await settle();
    qs(root(dialog), '[data-action="cancel"]').click();
    expect(root(dialog).querySelector('.rq-form')).toBeNull();
  });
});

describe('the form', () => {
  test('picking a kind keeps the typed title and text', async () => {
    const dialog = await open(fakeClient([listing()]));
    head(dialog, 'new-request').click();
    await settle();
    typeIn(dialog, 'Add lmfit', 'For the fit panel');
    qs(root(dialog), '.rq-kind[data-kind="environment"]').click();
    expect(qs(root(dialog), '.rq-kind[data-kind="environment"]').getAttribute('aria-pressed')).toBe(
      'true'
    );
    expect(titleField(dialog).value).toBe('Add lmfit');
    expect(textField(dialog).value).toBe('For the fit panel');
  });

  test('"Sent with the request" lists the origin facts and the mirror tracker', async () => {
    const dialog = await open(
      fakeClient([listing([], { mirror_tracker: 'als/osprey-deployment' })]),
      {
        form: {
          kind: 'machine_data',
          origin: 'limits',
          title: 'Add SR01C:HCM2:SP to the limits database',
          facts: { Channel: 'SR01C:HCM2:SP', 'Asked value': 1.5 },
          subject_key: 'limits:SR01C:HCM2:SP',
        },
      }
    );
    expect(
      qs(root(dialog), '.rq-kind[data-kind="machine_data"]').getAttribute('aria-pressed')
    ).toBe('true');
    expect(titleField(dialog).value).toBe('Add SR01C:HCM2:SP to the limits database');
    expect(facts(dialog)).toEqual({ Channel: 'SR01C:HCM2:SP', 'Asked value': '1.5' });
    expect(qs(root(dialog), '.rq-sent-tracker').textContent).toContain('als/osprey-deployment');
    expect(say(dialog)).toBe(SAY_GOES_TO_RECEIVERS);
  });

  test('without facts or a tracker it says nothing else is attached', async () => {
    const dialog = await open(fakeClient([listing()]), { form: {} });
    expect(facts(dialog)).toEqual({});
    expect(root(dialog).querySelector('.rq-sent-tracker')).toBeNull();
    expect(qs(root(dialog), '.rq-sent').textContent).toContain(NOTHING_ATTACHED);
  });

  test('an origin attachment line is listed', async () => {
    const dialog = await open(fakeClient([listing()]), {
      form: { kind: 'agent', origin: 'turn', turn_key: 'turn:1', attached: ['The answer text'] },
    });
    expect(root(dialog).querySelector('.rq-kinds')).toBeNull();
    expect(qs(root(dialog), '.rq-form-kind').textContent).toBe('Agent');
    expect(qs(root(dialog), '.rq-sent').textContent).toContain('The answer text');
  });

  test('with no receiver on the roster the form says the host operator gets it', async () => {
    const dialog = await open(fakeClient([listing([], { receiver_posture: 'none' })]), {
      form: {},
    });
    expect(say(dialog)).toBe(SAY_NO_RECEIVER);
    expect(SAY_NO_RECEIVER).toContain('Nobody in this deployment can answer');
    expect(SAY_NO_RECEIVER).toContain('host operator');
  });

  test('the posture arriving after the form opened redraws it, typing kept', async () => {
    /** @type {(v: any) => void} */
    let answer = () => {};
    const client = fakeClient([listing()]);
    client.list = vi.fn(() => new Promise((resolve) => (answer = resolve)));
    const dialog = await open(client, { form: {} });
    typeIn(dialog, 'Bluesky panel', 'owl shift');
    answer(ok(listing([], { receiver_posture: 'none' })));
    await settle();
    expect(say(dialog)).toBe(SAY_NO_RECEIVER);
    expect(titleField(dialog).value).toBe('Bluesky panel');
    expect(textField(dialog).value).toBe('owl shift');
  });

  test('New notice is a notice form with no kinds and no facts', async () => {
    const dialog = await open(fakeClient([listing([], { caller_is_receiver: true })]));
    head(dialog, 'new-notice').click();
    await settle();
    expect(qs(root(dialog), '.rq-detail-title').textContent).toBe('New notice');
    expect(root(dialog).querySelector('.rq-kinds')).toBeNull();
    expect(root(dialog).querySelector('.rq-sent')).toBeNull();
    expect(say(dialog)).toBe(SAY_NOTICE_GOES);
  });
});

describe('sending', () => {
  test('a send posts kind, title, text, origin, facts, subject key and a token, then opens the request', async () => {
    const landed = request({ id: 'sp:alice:e9', title: 'Add SR01C:HCM2:SP', kind: 'machine_data' });
    const client = fakeClient(
      [listing(), listing([landed])],
      [ok({ request: landed, duplicate: false })]
    );
    const dialog = await open(client, {
      form: {
        kind: 'machine_data',
        origin: 'limits',
        facts: { Channel: 'SR01C:HCM2:SP' },
        subject_key: 'limits:SR01C:HCM2:SP',
      },
    });
    typeIn(dialog, '  Add SR01C:HCM2:SP ', 'needed for the bump');
    await send(dialog);
    expect(client.file).toHaveBeenCalledTimes(1);
    const body = client.file.mock.calls[0][0];
    expect(body).toMatchObject({
      kind: 'machine_data',
      title: 'Add SR01C:HCM2:SP',
      text: 'needed for the bump',
      origin: 'limits',
      facts: { Channel: 'SR01C:HCM2:SP' },
      subject_key: 'limits:SR01C:HCM2:SP',
    });
    expect(typeof body.client_token).toBe('string');
    expect(body.client_token.length).toBeGreaterThan(0);
    expect(body).not.toHaveProperty('sender');
    expect(dialog.api.selected()).toBe('sp:alice:e9');
    expect(root(dialog).querySelector('.rq-form')).toBeNull();
  });

  test('an empty title sends nothing', async () => {
    const client = fakeClient([listing()], [ok({ request: request(), duplicate: false })]);
    const dialog = await open(client, { form: {} });
    typeIn(dialog, '   ');
    await send(dialog);
    expect(client.file).not.toHaveBeenCalled();
    expect(root(dialog).querySelector('.rq-form')).not.toBeNull();
  });

  test('a failed send shows the error, keeps every typed character, and the retry reuses the token', async () => {
    const landed = request({ id: 'sp:alice:e9', title: 'Bluesky panel' });
    const client = fakeClient(
      [listing(), listing([landed])],
      [UNAVAILABLE, ok({ request: landed, duplicate: false })]
    );
    const dialog = await open(client, { form: {} });
    const title = '  Bluesky panel  for login alice ';
    const text = 'Line one\n\n  line two with trailing space  \n';
    typeIn(dialog, title, text);
    await send(dialog);

    expect(say(dialog)).toBe(UNAVAILABLE.message);
    expect(qs(root(dialog), '.osprey-detail-foot .rq-say').classList.contains('flash')).toBe(true);
    expect(titleField(dialog).value).toBe(title);
    expect(textField(dialog).value).toBe(text);
    expect(dialog.api.selected()).toBeNull();

    await send(dialog);
    expect(client.file).toHaveBeenCalledTimes(2);
    const [first, second] = client.file.mock.calls.map((/** @type {any[]} */ c) => c[0]);
    expect(second.client_token).toBe(first.client_token);
    expect(dialog.api.selected()).toBe('sp:alice:e9');
  });

  test('a new form gets a new token', () => {
    expect(formState({}).token).not.toBe(formState({}).token);
  });

  test('the send button is disabled while a send is in flight', async () => {
    /** @type {(v: any) => void} */
    let answer = () => {};
    const client = fakeClient([listing()]);
    client.file = vi.fn(() => new Promise((resolve) => (answer = resolve)));
    const dialog = await open(client, { form: {} });
    typeIn(dialog, 'Bluesky panel');
    qs(root(dialog), '[data-action="send"]').click();
    const button = qs(root(dialog), '[data-action="send"]', HTMLButtonElement);
    expect(button.disabled).toBe(true);
    button.click();
    expect(client.file).toHaveBeenCalledTimes(1);
    answer(UNAVAILABLE);
    await settle();
    expect(qs(root(dialog), '[data-action="send"]', HTMLButtonElement).disabled).toBe(false);
  });

  test('a duplicate opens the waiting request and says so', async () => {
    const waiting = request({ id: 'sp:alice:e3', title: 'Widen the HCM01 limit' });
    const client = fakeClient([listing([waiting])], [ok({ request: waiting, duplicate: true })]);
    const dialog = await open(client, {
      form: { kind: 'machine_data', origin: 'limits', subject_key: 'limits:HCM01' },
    });
    typeIn(dialog, 'Widen the HCM01 limit again');
    await send(dialog);
    expect(dialog.api.selected()).toBe('sp:alice:e3');
    expect(say(dialog)).toBe(SAY_DUPLICATE);
  });

  test('a notice posts kind notice', async () => {
    const posted = request({ id: 'sp:carol:n1', kind: 'notice', sender: 'carol' });
    const client = fakeClient(
      [listing([], { caller_is_receiver: true }), listing([posted], { caller_is_receiver: true })],
      [ok({ request: posted, duplicate: false })]
    );
    const dialog = await open(client, { login: 'carol' });
    head(dialog, 'new-notice').click();
    await settle();
    typeIn(dialog, 'Terminal rebuild at 07:00');
    await send(dialog);
    expect(client.file.mock.calls[0][0]).toMatchObject({
      kind: 'notice',
      title: 'Terminal rebuild at 07:00',
      origin: 'form',
    });
  });
});

describe('openRequestForm', () => {
  test('opens the dialog with the form prefilled', async () => {
    const client = fakeClient([listing()]);
    const dialog = openRequestForm(
      { kind: 'access', title: 'Write tier', facts: { Tool: 'write_channel' }, origin: 'chip' },
      { client, login: 'alice', now: () => NOW }
    );
    opened.push(dialog);
    await settle();
    expect(activeRequestsDialog()).toBe(dialog);
    expect(titleField(dialog).value).toBe('Write tier');
    expect(facts(dialog)).toEqual({ Tool: 'write_channel' });
  });

  test('reuses the dialog already open', async () => {
    const dialog = await open(fakeClient([listing([request()])]));
    dialog.api.select('sp:alice:e1');
    await settle();
    const again = openRequestForm({ kind: 'problem', title: 'Archiver panel empty' });
    expect(again).toBe(dialog);
    expect(document.querySelectorAll('.osprey-list-detail').length).toBe(1);
    expect(titleField(dialog).value).toBe('Archiver panel empty');
    expect(dialog.api.selected()).toBeNull();
  });

  test('a closed dialog is not reused', async () => {
    const dialog = await open(fakeClient([listing()]));
    dialog.close();
    expect(activeRequestsDialog()).toBeNull();
  });
});

describe('formBody', () => {
  test('omits an absent subject key and turn key', () => {
    const body = formBody({ ...formState({}), title: 'x' });
    expect(body).not.toHaveProperty('subject_key');
    expect(body).not.toHaveProperty('turn_key');
    expect(body.origin).toBe('form');
  });

  test('carries an Agent request turn key', () => {
    const body = formBody({ ...formState({ kind: 'agent', turn_key: 't:1' }), title: 'Wrong' });
    expect(body).toMatchObject({ kind: 'agent', turn_key: 't:1' });
  });
});

describe('fileRequest', () => {
  /** @param {number} status @param {any} payload */
  const respond = (status, payload) =>
    vi.fn(
      async () =>
        new Response(typeof payload === 'string' ? payload : JSON.stringify(payload), { status })
    );

  test('posts JSON to the requests path and answers the body', async () => {
    const landed = request();
    const fetch = respond(200, { request: landed, duplicate: false });
    const result = await fileRequest({ kind: 'access', title: 't' }, { fetch });
    expect(result).toEqual({ ok: true, status: 200, data: { request: landed, duplicate: false } });
    const [url, init] = /** @type {any[]} */ (fetch.mock.calls[0]);
    expect(String(url).endsWith(REQUESTS_PATH)).toBe(true);
    expect(init.method).toBe('POST');
    expect(JSON.parse(init.body)).toEqual({ kind: 'access', title: 't' });
  });

  test('a 503 is the record unreachable, nothing sent', async () => {
    const result = await fileRequest(
      {},
      { fetch: respond(503, { detail: { reason: 'record_unavailable', detail: 'down' } }) }
    );
    expect(result.ok).toBe(false);
    expect(result).toMatchObject({ status: 503, reason: 'record_unavailable' });
    expect(/** @type {any} */ (result).message).toContain('Nothing was sent');
  });

  test('a 504 not_confirmed says a second send is not filed twice', async () => {
    const result = await fileRequest(
      {},
      { fetch: respond(504, { detail: { reason: 'not_confirmed', detail: 'late' } }) }
    );
    expect(/** @type {any} */ (result).message).toContain('not filed twice');
  });

  test('an HTML error page is not parsed as JSON', async () => {
    const result = await fileRequest({}, { fetch: respond(502, '<html>bad gateway</html>') });
    expect(result).toMatchObject({ ok: false, status: 502 });
  });

  test('a validation 422 list detail gives a generic line', async () => {
    const result = await fileRequest(
      {},
      { fetch: respond(422, { detail: [{ loc: ['body', 'title'], msg: 'too short' }] }) }
    );
    expect(result).toMatchObject({ ok: false, status: 422, reason: null });
  });

  test('a network failure resolves, never throws', async () => {
    const fetch = vi.fn(async () => {
      throw new TypeError('offline');
    });
    const result = await fileRequest({}, { fetch });
    expect(result).toMatchObject({ ok: false, status: 0 });
  });
});

const SESSION = '11111111-2222-3333-4444-555555555555';

/** @param {any} dialog */
const contextBox = (dialog) => qs(root(dialog), '.rq-form-context input', HTMLInputElement);

/** @param {any} dialog */
function tickContext(dialog) {
  const box = contextBox(dialog);
  box.checked = true;
  box.dispatchEvent(new Event('change'));
}

describe('the Problem kind (what the Feedback form offered)', () => {
  test('offers the session-context switch, names what else goes, and no tracker', async () => {
    setProblemContextSource({ sessionId: () => SESSION });
    const dialog = await open(
      fakeClient([listing([], { mirror_tracker: 'als/osprey-deployment' })]),
      { form: { kind: 'problem' } }
    );
    const box = contextBox(dialog);
    expect(box.checked).toBe(false);
    expect(box.disabled).toBe(false);
    const sent = qs(root(dialog), '.rq-sent').textContent;
    expect(sent).toContain(PROBLEM_CONTEXT_HINT);
    expect(sent).toContain(PROBLEM_ALWAYS);
    expect(sent).not.toContain(NOTHING_ATTACHED);
    expect(root(dialog).querySelector('.rq-sent-tracker')).toBeNull();
    expect(say(dialog)).toBe(SAY_PROBLEM);
  });

  test('with no session the switch is off and says so', async () => {
    const dialog = await open(fakeClient([listing()]), { form: { kind: 'problem' } });
    expect(contextBox(dialog).disabled).toBe(true);
    expect(qs(root(dialog), '.rq-sent').textContent).toContain(PROBLEM_NO_SESSION);
  });

  test('with nobody to answer the foot says the host operator gets it', async () => {
    const dialog = await open(fakeClient([listing([], { receiver_posture: 'none' })]), {
      form: { kind: 'problem' },
    });
    expect(say(dialog)).toBe(SAY_NO_RECEIVER);
  });

  test('a send goes through the Feedback route with the ticked context, then opens the request', async () => {
    setProblemContextSource({ sessionId: () => SESSION, scrollback: () => '$ osprey orm' });
    const landed = request({ id: 'sp:alice:fb1', kind: 'problem', origin: 'feedback' });
    const client = fakeClient(
      [listing(), listing([landed])],
      [ok({ request: landed, duplicate: false })]
    );
    const dialog = await open(client, { form: {} });
    qs(root(dialog), '.rq-kind[data-kind="problem"]').click();
    typeIn(dialog, 'ORM panel freezes', 'It hangs on open.');
    tickContext(dialog);
    await send(dialog);
    expect(client.file).not.toHaveBeenCalled();
    expect(client.fileProblem).toHaveBeenCalledWith({
      text: 'ORM panel freezes\n\nIt hangs on open.',
      contextOn: true,
      sessionId: SESSION,
      scrollback: '$ osprey orm',
    });
    expect(dialog.api.selected()).toBe('sp:alice:fb1');
  });

  test('an unticked switch sends no context and no scrollback', () => {
    const scrollback = vi.fn(() => 'never read');
    setProblemContextSource({ sessionId: () => SESSION, scrollback });
    const state = formState({ kind: 'problem', title: 'Broken' });
    expect(problemSend(state)).toEqual({
      text: 'Broken',
      contextOn: false,
      sessionId: SESSION,
      scrollback: '',
    });
    expect(scrollback).not.toHaveBeenCalled();
  });

  test('a failed send keeps the typed text and the switch', async () => {
    setProblemContextSource({ sessionId: () => SESSION });
    const failed = { ok: false, status: 0, reason: null, message: 'The request was not sent.' };
    const client = fakeClient([listing()], [failed]);
    const dialog = await open(client, { form: { kind: 'problem' } });
    typeIn(dialog, 'ORM panel freezes', 'It hangs.');
    tickContext(dialog);
    await send(dialog);
    expect(say(dialog)).toBe('The request was not sent.');
    expect(titleField(dialog).value).toBe('ORM panel freezes');
    expect(textField(dialog).value).toBe('It hangs.');
    expect(contextBox(dialog).checked).toBe(true);
  });
});

describe('fileProblem', () => {
  /** @param {number} status @param {any} payload */
  const respond = (status, payload) =>
    vi.fn(async () => new Response(JSON.stringify(payload), { status }));

  const problem = {
    text: 'ORM panel freezes\n\nIt hangs.',
    contextOn: true,
    sessionId: SESSION,
    scrollback: '$ osprey orm',
  };

  test('posts one Local feedback submission with the context and answers the request', async () => {
    const landed = request({ id: 'sp:alice:fb1', kind: 'problem' });
    const fetch = respond(200, { id: 'fb1', request_id: 'sp:alice:fb1', request: landed });
    const result = await fileProblem(problem, { fetch });
    expect(result).toEqual({ ok: true, status: 200, data: { request: landed, duplicate: false } });
    expect(fetch).toHaveBeenCalledTimes(1);
    const [url, init] = /** @type {any[]} */ (fetch.mock.calls[0]);
    expect(String(url).endsWith('/api/feedback')).toBe(true);
    expect(JSON.parse(init.body)).toEqual({
      text: 'ORM panel freezes\n\nIt hangs.',
      channel: 'local',
      include_metadata: true,
      include_context: true,
      session_id: SESSION,
      scrollback: '$ osprey orm',
    });
  });

  test('unticked, neither the session nor the scrollback travels', async () => {
    const fetch = respond(200, { id: 'fb1', request_id: 'sp:alice:fb1', request: null });
    await fileProblem({ ...problem, contextOn: false }, { fetch });
    const body = JSON.parse(/** @type {any[]} */ (fetch.mock.calls[0])[1].body);
    expect(body.include_context).toBe(false);
    expect(body).not.toHaveProperty('session_id');
    expect(body).not.toHaveProperty('scrollback');
  });

  test('a request that did not read back in time is named by its id', async () => {
    const fetch = respond(200, { id: 'fb1', request_id: 'sp:alice:fb1', request: null });
    const result = await fileProblem(problem, { fetch });
    expect(result).toEqual({
      ok: true,
      status: 200,
      data: { request: { id: 'sp:alice:fb1' }, duplicate: false },
    });
  });

  test('a submission the server did not file as a request says so', async () => {
    const fetch = respond(200, { id: 'fb1', request_id: null, request: null });
    const result = await fileProblem(problem, { fetch });
    expect(result).toMatchObject({ ok: false, message: PROBLEM_NOT_A_REQUEST });
  });

  test('a refused write is a failure carrying the server line', async () => {
    const fetch = respond(500, { detail: 'could not record the feedback submission' });
    const result = await fileProblem(problem, { fetch });
    expect(result.ok).toBe(false);
    expect(/** @type {any} */ (result).message).toContain('could not record');
  });

  test('a network failure resolves, never throws', async () => {
    const fetch = vi.fn(async () => {
      throw new TypeError('offline');
    });
    const result = await fileProblem(problem, { fetch });
    expect(result).toMatchObject({ ok: false, status: 0 });
  });
});
