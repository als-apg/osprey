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

import {
  ATTACHED_LABEL,
  ATTACHED_SAYS,
  ATTACH_LABEL,
  ATTACH_NONE,
  ATTACH_SAYS,
  REQUESTS_PATH,
} from '../../../src/osprey/interfaces/web_terminal/static/js/requests-client.js';
import {
  FORM_KINDS,
  LOGIN_SENT,
  SAY_DUPLICATE,
  SAY_GOES_TO_RECEIVERS,
  SAY_NO_RECEIVER,
  SAY_NOTICE_GOES,
  fileRequest,
  formBody,
  formState,
  openRequestForm,
  WRITE_ACCESS,
  WRITE_ACCESS_LABEL,
  WRITE_ACCESS_OFFER,
  WRITE_ACCESS_SAYS,
  sessionHolds,
  setSessionSource,
  setStandingSource,
  writeAccessTitle,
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
    state: 'open',
    thread: [],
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
    tracker_configured: false,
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
      return ok(answer.requests.find((/** @type {any} */ r) => r.id === id));
    }),
    session: vi.fn(async () => ok({ turns: [], truncated: false, steps: 0 })),
    file: vi.fn(async () => files[Math.min(sent++, files.length - 1)]),
    reply: vi.fn(),
    close: vi.fn(),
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
  setSessionSource({});
  setStandingSource({});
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

  test('"Sent with the request" lists the origin facts and names no tracker', async () => {
    const dialog = await open(fakeClient([listing([], { tracker_configured: true })]), {
      form: {
        kind: 'machine_data',
        origin: 'limits',
        title: 'Add SR01C:HCM2:SP to the limits database',
        facts: { Channel: 'SR01C:HCM2:SP', 'Asked value': 1.5 },
        subject_key: 'limits:SR01C:HCM2:SP',
      },
    });
    expect(
      qs(root(dialog), '.rq-kind[data-kind="machine_data"]').getAttribute('aria-pressed')
    ).toBe('true');
    expect(titleField(dialog).value).toBe('Add SR01C:HCM2:SP to the limits database');
    expect(facts(dialog)).toEqual({ Channel: 'SR01C:HCM2:SP', 'Asked value': '1.5' });
    expect(qs(root(dialog), '.rq-sent').textContent).not.toContain('A copy goes to');
    expect(say(dialog)).toBe(SAY_GOES_TO_RECEIVERS);
  });

  test('a refusal code fact reads in plain words', async () => {
    const dialog = await open(fakeClient([listing()]), {
      form: { kind: 'access', facts: { reason: 'readonly_run', violation_type: 'MIN_EXCEEDED' } },
    });
    const values = [...root(dialog).querySelectorAll('.rq-facts dd')].map((dd) => dd.textContent);
    expect(values).toEqual(['Deployment runs read-only', 'Below the lower limit']);
  });

  test('the login line follows the attach switch, with or without facts', async () => {
    for (const form of [{}, { kind: 'machine_data', facts: { channel: 'SR01C:HCM2:SP' } }]) {
      const dialog = await open(fakeClient([listing()]), { form });
      const sent = qs(root(dialog), '.rq-sent');
      const last = sent.lastElementChild;
      expect(last?.textContent).toBe(LOGIN_SENT);
      expect(last?.previousElementSibling?.classList.contains('rq-form-attach-row')).toBe(true);
      expect(sent.textContent).not.toContain('Nothing else');
      dialog.close();
    }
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
const attachBox = (dialog) => qs(root(dialog), '.rq-form-attach input', HTMLInputElement);

/** @param {any} dialog */
const attachRow = (dialog) => qs(root(dialog), '.rq-form-attach-row');

describe('Attach this session', () => {
  test.each(FORM_KINDS)(
    'the %s kind offers the switch, on by default, with its line',
    async (kind) => {
      setSessionSource({ sessionId: () => SESSION });
      const dialog = await open(fakeClient([listing()]), { form: { kind } });
      const box = attachBox(dialog);
      expect(box.checked).toBe(true);
      expect(box.disabled).toBe(false);
      expect(attachRow(dialog).textContent).toBe(`${ATTACH_LABEL}${ATTACH_SAYS}`);
    }
  );

  test('a prefilled offer with a fixed kind offers it too', async () => {
    setSessionSource({ sessionId: () => SESSION });
    const dialog = await open(fakeClient([listing()]), {
      form: { kind: 'agent', origin: 'turn', turn_key: 'turn:1' },
    });
    expect(attachBox(dialog).checked).toBe(true);
  });

  test('the line reads as the client says it: the label and the admins line', () => {
    expect(ATTACH_LABEL).toBe('Attach this session (recommended)');
    expect(ATTACH_SAYS).toBe('Admins can read this session up to now.');
  });

  test("the form's line and the dialog's attached-session label say the same thing (FR6)", () => {
    // Both are the client's constants: the same grant, the same session,
    // read before filing ("up to now") and after it ("up to the filing").
    expect(ATTACHED_LABEL.toLowerCase()).toContain('session');
    expect(ATTACH_LABEL.toLowerCase()).toContain('attach this session');
    expect(ATTACH_SAYS.replace('up to now', '')).toBe(
      ATTACHED_SAYS.replace('up to the filing', '')
    );
  });

  test('a New notice offers no switch', async () => {
    setSessionSource({ sessionId: () => SESSION });
    const dialog = await open(fakeClient([listing([], { caller_is_receiver: true })]), {
      form: { kind: 'notice' },
    });
    expect(root(dialog).querySelector('.rq-form-attach')).toBeNull();
  });

  test('with no session the switch is off, disabled, and says so', async () => {
    const dialog = await open(fakeClient([listing()]), { form: { kind: 'problem' } });
    expect(attachBox(dialog).checked).toBe(false);
    expect(attachBox(dialog).disabled).toBe(true);
    expect(attachRow(dialog).textContent).toContain(ATTACH_NONE);
    expect(attachRow(dialog).textContent).not.toContain(ATTACH_SAYS);
  });

  test('a session with no conversation yet is no session: off, disabled, nothing sent', async () => {
    const holds = vi.fn(async () => false);
    setSessionSource({ sessionId: () => SESSION, holds });
    const landed = request({ id: 'sp:alice:e7' });
    const client = fakeClient([listing()], [ok({ request: landed, duplicate: false })]);
    const dialog = await open(client, { form: { kind: 'access' } });
    expect(holds).toHaveBeenCalledWith(SESSION);
    expect(attachBox(dialog).checked).toBe(false);
    expect(attachBox(dialog).disabled).toBe(true);
    expect(attachRow(dialog).textContent).toContain(ATTACH_NONE);
    typeIn(dialog, 'Read the injector BPMs');
    await send(dialog);
    const body = client.file.mock.calls[0][0];
    expect(body).not.toHaveProperty('attach_session');
    expect(body).not.toHaveProperty('session_key');
  });

  test('a session the source says holds a conversation is offered on', async () => {
    setSessionSource({ sessionId: () => SESSION, holds: async () => true });
    const dialog = await open(fakeClient([listing()]), { form: { kind: 'access' } });
    expect(attachBox(dialog).checked).toBe(true);
    expect(attachBox(dialog).disabled).toBe(false);
    expect(attachRow(dialog).textContent).toBe(`${ATTACH_LABEL}${ATTACH_SAYS}`);
  });

  test('until the source answers, the switch is off; a source that throws is no session', async () => {
    /** @type {(held: boolean) => void} */
    let answer = () => {};
    setSessionSource({
      sessionId: () => SESSION,
      holds: () => new Promise((resolve) => (answer = resolve)),
    });
    const dialog = await open(fakeClient([listing()]), { form: { kind: 'access' } });
    expect(attachBox(dialog).disabled).toBe(true);
    answer(true);
    await settle();
    expect(attachBox(dialog).checked).toBe(true);

    setSessionSource({
      sessionId: () => SESSION,
      holds: async () => {
        throw new Error('down');
      },
    });
    head(dialog, 'new-request').click();
    await settle();
    expect(attachBox(dialog).disabled).toBe(true);
  });

  test('a Problem files through the requests route with the session attached', async () => {
    setSessionSource({ sessionId: () => SESSION });
    const landed = request({ id: 'sp:alice:e5', kind: 'problem' });
    const client = fakeClient(
      [listing(), listing([landed])],
      [ok({ request: landed, duplicate: false })]
    );
    const dialog = await open(client, { form: {} });
    qs(root(dialog), '.rq-kind[data-kind="problem"]').click();
    typeIn(dialog, 'ORM panel freezes', 'It hangs on open.');
    await send(dialog);
    expect(client.file).toHaveBeenCalledTimes(1);
    expect(client.file.mock.calls[0][0]).toMatchObject({
      kind: 'problem',
      title: 'ORM panel freezes',
      text: 'It hangs on open.',
      attach_session: true,
      session_key: SESSION,
    });
    expect(dialog.api.selected()).toBe('sp:alice:e5');
  });

  test('a Problem says who gets it like every other kind', async () => {
    const dialog = await open(fakeClient([listing()]), { form: { kind: 'problem' } });
    expect(say(dialog)).toBe(SAY_GOES_TO_RECEIVERS);
  });

  test('switched off, the send names no session', async () => {
    setSessionSource({ sessionId: () => SESSION });
    const landed = request({ id: 'sp:alice:e6' });
    const client = fakeClient([listing()], [ok({ request: landed, duplicate: false })]);
    const dialog = await open(client, { form: {} });
    const box = attachBox(dialog);
    box.checked = false;
    box.dispatchEvent(new Event('change'));
    typeIn(dialog, 'Logbook panel');
    await send(dialog);
    const body = client.file.mock.calls[0][0];
    expect(body).not.toHaveProperty('attach_session');
    expect(body).not.toHaveProperty('session_key');
  });

  test('the switch survives a kind change and a failed send', async () => {
    setSessionSource({ sessionId: () => SESSION });
    const failed = { ok: false, status: 0, reason: null, message: 'Nothing was sent.' };
    const client = fakeClient([listing()], [failed]);
    const dialog = await open(client, { form: {} });
    const box = attachBox(dialog);
    box.checked = false;
    box.dispatchEvent(new Event('change'));
    qs(root(dialog), '.rq-kind[data-kind="problem"]').click();
    expect(attachBox(dialog).checked).toBe(false);
    typeIn(dialog, 'ORM panel freezes');
    await send(dialog);
    expect(say(dialog)).toBe('Nothing was sent.');
    expect(attachBox(dialog).checked).toBe(false);
  });
});

describe('formBody and the session', () => {
  test('on, with a session: attach_session and the session key', () => {
    setSessionSource({ sessionId: () => SESSION });
    const body = formBody(formState({ kind: 'access', title: 'Write tier' }));
    expect(body).toMatchObject({ attach_session: true, session_key: SESSION });
  });

  test('the session is read at send time, not when the form opened', () => {
    const state = formState({ kind: 'access', title: 'Write tier' });
    setSessionSource({ sessionId: () => SESSION });
    expect(formBody(state).session_key).toBe(SESSION);
  });

  test('no session: nothing attached', () => {
    const body = formBody(formState({ kind: 'access', title: 'Write tier' }));
    expect(body).not.toHaveProperty('attach_session');
    expect(body).not.toHaveProperty('session_key');
  });

  test('a Notice never attaches one', () => {
    setSessionSource({ sessionId: () => SESSION });
    const body = formBody(formState({ kind: 'notice', title: 'Beam down at 6' }));
    expect(body).not.toHaveProperty('attach_session');
  });

  test('a session source that throws attaches nothing', () => {
    setSessionSource({
      sessionId: () => {
        throw new Error('no terminal');
      },
    });
    const body = formBody(formState({ kind: 'access', title: 'Write tier' }));
    expect(body).not.toHaveProperty('session_key');
  });
});

describe('sessionHolds', () => {
  test('asks the attachable route for the key and answers its flag', async () => {
    const fetch = vi.fn(async () => new Response(JSON.stringify({ attachable: true })));
    expect(await sessionHolds(SESSION, { fetch })).toBe(true);
    const [url] = /** @type {any[]} */ (fetch.mock.calls[0]);
    expect(String(url)).toContain(`${REQUESTS_PATH}/attachable?session_key=${SESSION}`);
  });

  test.each([
    ['not attachable', 200, { attachable: false }],
    ['a refused read', 404, { detail: 'Not Found' }],
    ['a broken body', 200, '<html>'],
  ])('%s is false', async (_name, status, payload) => {
    const body = typeof payload === 'string' ? payload : JSON.stringify(payload);
    const fetch = vi.fn(async () => new Response(body, { status }));
    expect(await sessionHolds(SESSION, { fetch })).toBe(false);
  });
});

describe('fileRequest and a refused session', () => {
  test.each([
    ['session_not_yours', 403, 'No session of yours under this key.'],
    ['invalid_session', 422, 'This session cannot be attached.'],
    ['session_required', 422, 'No session to attach.'],
  ])('%s is a plain line', async (reason, status, line) => {
    const fetch = vi.fn(
      async () => new Response(JSON.stringify({ detail: { reason, detail: 'x' } }), { status })
    );
    const result = await fileRequest({ kind: 'access' }, { fetch });
    expect(result).toMatchObject({ ok: false, status, reason, message: line });
  });
});

// ---------------------------------------------------------------------------
// Write access for this login
// ---------------------------------------------------------------------------

/** @param {any} dialog */
const subjectBox = (dialog) =>
  /** @type {HTMLInputElement | null} */ (root(dialog).querySelector('.rq-form-subject input'));

/** @param {any} dialog */
function pickKind(dialog, /** @type {string} */ kind) {
  qs(root(dialog), `.rq-kind[data-kind="${kind}"]`).click();
}

/** @param {any} dialog */
function toggleSubject(dialog) {
  const box = /** @type {HTMLInputElement} */ (subjectBox(dialog));
  box.checked = !box.checked;
  box.dispatchEvent(new Event('change'));
}

/** Every text in the form a person reads, inputs' values included. */
function formText(/** @type {any} */ dialog) {
  const form = qs(root(dialog), '.rq-form');
  const values = [...form.querySelectorAll('input, textarea')].map(
    (el) => /** @type {HTMLInputElement} */ (el).value
  );
  return `${form.textContent} ${values.join(' ')}`;
}

describe('Write access for this login', () => {
  test('a login whose tier writes nothing is offered it under Access', async () => {
    setStandingSource({ writeTier: () => 'never' });
    const dialog = await open(fakeClient([listing()]), { form: {} });
    expect(subjectBox(dialog)).not.toBeNull();
    expect(qs(root(dialog), '.rq-form-subject').textContent).toContain(WRITE_ACCESS_LABEL);
    expect(qs(root(dialog), '.rq-form-subject-says').textContent).toBe(WRITE_ACCESS_OFFER);
    expect(/** @type {HTMLInputElement} */ (subjectBox(dialog)).checked).toBe(false);
  });

  test.each([['asked'], ['allowed'], ['unknown'], [null]])(
    'a login at tier %s is not offered it',
    async (tier) => {
      setStandingSource({ writeTier: () => tier });
      const dialog = await open(fakeClient([listing()]), { form: {} });
      expect(subjectBox(dialog)).toBeNull();
    }
  );

  test('only Access offers it', async () => {
    setStandingSource({ writeTier: () => 'never' });
    const dialog = await open(fakeClient([listing()]), { form: {} });
    pickKind(dialog, 'problem');
    expect(subjectBox(dialog)).toBeNull();
  });

  test('filed from the form: the subject, no facts, a plain title and origin form', async () => {
    setStandingSource({ writeTier: () => 'never' });
    const landed = request({ id: 'sp:alice:w1', subject_key: WRITE_ACCESS, checkable: 'start' });
    const client = fakeClient(
      [listing(), listing([landed])],
      [ok({ request: landed, duplicate: false })]
    );
    const dialog = await open(client, { form: {} });
    toggleSubject(dialog);
    expect(titleField(dialog).value).toBe('Write access for login alice');
    expect(qs(root(dialog), '.rq-form-subject-says').textContent).toBe(WRITE_ACCESS_SAYS);
    expect(formText(dialog)).not.toMatch(/mcp__|tier_never|checkable/);
    typeIn(dialog, titleField(dialog).value, 'Orbit response on Monday');
    await send(dialog);
    const body = client.file.mock.calls[0][0];
    expect(body).toMatchObject({
      kind: 'access',
      title: 'Write access for login alice',
      origin: 'form',
      facts: {},
      subject_key: WRITE_ACCESS,
    });
  });

  test("switched off again, the subject and the subject's title go", async () => {
    setStandingSource({ writeTier: () => 'never' });
    const dialog = await open(fakeClient([listing()]), { form: {} });
    toggleSubject(dialog);
    toggleSubject(dialog);
    expect(titleField(dialog).value).toBe('');
    const state = formState({ kind: 'access', subject_key: WRITE_ACCESS }, { login: 'alice' });
    expect(formBody({ ...state, kind: 'problem' })).not.toHaveProperty('subject_key');
  });

  test('a title the person typed is kept when it is switched on', async () => {
    setStandingSource({ writeTier: () => 'never' });
    const dialog = await open(fakeClient([listing()]), { form: {} });
    typeIn(dialog, 'Write the BTS correctors');
    toggleSubject(dialog);
    expect(titleField(dialog).value).toBe('Write the BTS correctors');
  });

  test("a refused write's offer opens it on, titled for the login, with no facts", async () => {
    const dialog = await open(fakeClient([listing()]), {
      form: {
        kind: 'access',
        title: '',
        facts: { tool: 'x' },
        subject_key: WRITE_ACCESS,
        origin: 'chip',
      },
    });
    expect(/** @type {HTMLInputElement} */ (subjectBox(dialog)).checked).toBe(true);
    expect(titleField(dialog).value).toBe('Write access for login alice');
    expect(facts(dialog)).toEqual({});
    expect(formText(dialog)).not.toMatch(/mcp__|tier_never/);
  });

  test('the title names the login, or says this login without one', () => {
    expect(writeAccessTitle('bob')).toBe('Write access for login bob');
    expect(writeAccessTitle('')).toBe('Write access for this login');
  });

  test('a standing source that throws offers nothing', async () => {
    setStandingSource({
      writeTier: () => {
        throw new Error('no state');
      },
    });
    const dialog = await open(fakeClient([listing()]), { form: {} });
    expect(subjectBox(dialog)).toBeNull();
  });
});
