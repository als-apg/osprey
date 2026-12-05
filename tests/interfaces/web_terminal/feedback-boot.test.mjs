/**
 * OSPREY Web Terminal — feedback boot wiring (feedback-boot.js).
 *
 * This is the integration seam: the sidebar's Feedback row, the dialog, the
 * transport and the deployment's configuration only ever meet here, so the
 * properties pinned below are the ones no single-module suite can see.
 *
 *   1. ORDER. For the trackers and Email the clipboard write and the browser handoff
 *      must both be issued inside the click turn, before the POST settles.
 *      Asserted with ZERO awaits after the click — one microtask is already
 *      too late for Safari's transient user activation.
 *   2. The sidebar's Docs anchor takes the deployment's `docs_url`, and
 *      a deployment that blanks it gets none.
 *   3. Scrollback is captured in the click turn and travels only when the
 *      session-context box is ticked.
 *
 * The DOM fixture is sliced out of the shipped index.html rather than retyped,
 * so a template change cannot leave these tests describing markup that no
 * longer exists.
 *
 *   npx vitest run tests/interfaces/web_terminal/feedback-boot.test.mjs
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

import { initFeedback } from '../../../src/osprey/interfaces/web_terminal/static/js/feedback-boot.js';
import {
  initRequests,
  stopRequests,
} from '../../../src/osprey/interfaces/web_terminal/static/js/requests-boot.js';
import {
  formBody,
  formState,
  setSessionSource,
} from '../../../src/osprey/interfaces/web_terminal/static/js/requests-form.js';
import { qs } from '../_support/dom.mjs';

// `import.meta.dirname` is a plain string, so it sidesteps happy-dom's
// override of the global URL (which breaks fileURLToPath(new URL(...)) here).
const STATIC_DIR = join(import.meta.dirname, '../../../src/osprey/interfaces/web_terminal/static');
const indexHtml = readFileSync(join(STATIC_DIR, 'index.html'), 'utf8');

const DOCS_URL = 'https://docs.example.org/osprey';
const REPO = 'acme/osprey';
const EMAIL = 'maintainers@example.org';
const GITLAB_URL = 'https://git.example.org/controls/osprey';

/** `/api/panels` tracker entries, as the server resolves them. */
const GH_TRACKER = { kind: 'github', label: 'GitHub', repo: REPO };
const GL_TRACKER = { kind: 'gitlab', label: 'Facility GitLab', url: GITLAB_URL };

/** The radio values boot derives for them. */
const GH = `github:${REPO}`;
const GL = `gitlab:${GITLAB_URL}`;
const SESSION = '11111111-2222-3333-4444-555555555555';

/**
 * The `<div class="sidebar-foot">…</div>` subtree (the Docs, Feedback and
 * ☰ More rows), verbatim from the shipped template, by counting <div> depth
 * from its opening tag.
 *
 * @returns {string}
 */
function sidebarFootMarkup() {
  const open = '<div class="sidebar-foot">';
  const start = indexHtml.indexOf(open);
  expect(start, 'index.html has no .sidebar-foot').toBeGreaterThan(-1);
  const tags = /<div\b[^>]*>|<\/div\s*>/g;
  tags.lastIndex = start;
  let depth = 0;
  /** @type {RegExpExecArray|null} */
  let match = null;
  while ((match = tags.exec(indexHtml)) !== null) {
    depth += match[0].startsWith('</') ? -1 : 1;
    if (depth === 0) return indexHtml.slice(start, tags.lastIndex);
  }
  throw new Error('unbalanced .sidebar-foot in index.html');
}

/** A `Response` slice with a JSON body, as the transport reads it. */
/** @param {Record<string, unknown>} body @param {number} [status] */
function jsonResponse(body, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    text: () => Promise.resolve(JSON.stringify(body)),
  };
}

/**
 * A fake xterm terminal over a list of physical rows — the duck-type
 * `captureScrollback` walks (see scrollback-capture.test.mjs).
 *
 * @param {string[]} rows
 */
function fakeTerm(rows) {
  return {
    buffer: {
      active: {
        length: rows.length,
        /** @param {number} i */
        getLine(i) {
          const text = rows[i];
          if (text === undefined) return undefined;
          return {
            isWrapped: false,
            translateToString() {
              return text;
            },
          };
        },
      },
    },
  };
}

/**
 * A config-read `Response` slice: what `readConfigJson` reads (`ok`, `status`,
 * `statusText`, `json()`).
 * @param {any} body @param {number} [status]
 */
function readResponse(body, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText: status === 200 ? 'OK' : 'Service Unavailable',
    json: () => Promise.resolve(body),
  };
}

/**
 * Put `clipboard` in place of the page's own `navigator.clipboard` for one
 * test. An own property shadows the prototype getter; `restoreClipboard`
 * deletes it again.
 * @param {any} clipboard
 */
function installClipboard(clipboard) {
  Object.defineProperty(navigator, 'clipboard', { value: clipboard, configurable: true });
}

function restoreClipboard() {
  if (Object.prototype.hasOwnProperty.call(navigator, 'clipboard')) {
    Reflect.deleteProperty(navigator, 'clipboard');
  }
}

/**
 * Boot the feature over a fresh fixture, with the page's own globals — fetch,
 * the clipboard, window.open and location — standing in for the network and
 * the browser. `reads` records the two config GETs; `fetch` records the POSTs
 * (and a test may re-implement it to hold a POST in flight).
 *
 * @param {object} [over]
 * @param {any} [over.panels] - the `/api/panels` body (null to fail the read)
 * @param {any} [over.health] - the `/health` body (null to fail the read)
 * @param {any} [over.response] - what the POST resolves with
 * @param {string|null} [over.sessionId]
 * @param {any} [over.terminal]
 * @param {any} [over.clipboard]
 * @param {boolean} [over.settle] - false leaves the config reads hanging
 * @param {boolean} [over.hangHealth] - hang `/health` only
 * @param {Promise<any>} [over.panelsGate] - a promise the `/api/panels` read
 *   waits on before resolving with `over.panels`
 * @param {boolean} [over.requestsOffered] - the page does not carry
 *   `html[data-requests="off"]` (default false: the Feedback dialog is the
 *   door of a page without Requests)
 */
async function boot(over = {}) {
  document.body.innerHTML = sidebarFootMarkup();
  if (over.requestsOffered === true) delete document.documentElement.dataset.requests;
  else document.documentElement.dataset.requests = 'off';

  const panels =
    over.panels === undefined
      ? { docs_url: DOCS_URL, feedback_trackers: [GH_TRACKER], feedback_email: EMAIL }
      : over.panels;
  const health = over.health === undefined ? { version: '9.9.9' } : over.health;

  /** @type {import('vitest').Mock<(url: string, init: any) => Promise<any>>} */
  const reads = vi.fn(
    /** @param {string} url */ (url) => {
      if (over.settle === false) return new Promise(() => {});
      if (over.hangHealth === true && url.endsWith('/health')) return new Promise(() => {});
      const body = url.endsWith('/health') ? health : panels;
      if (body === null) return Promise.resolve(readResponse(null, 503));
      if (over.panelsGate !== undefined && !url.endsWith('/health')) {
        return over.panelsGate.then(() => readResponse(body));
      }
      return Promise.resolve(readResponse(body));
    }
  );
  /** @type {import('vitest').Mock<(url: string, init: any) => Promise<any>>} */
  const posts = vi.fn(() =>
    Promise.resolve(over.response ?? jsonResponse({ id: 'fb-1', payload: 'PAYLOAD' }))
  );
  vi.stubGlobal(
    'fetch',
    vi.fn((/** @type {string} */ url, /** @type {any} */ init) =>
      init?.method === 'POST' ? posts(url, init) : reads(url, init)
    )
  );
  const clipboard =
    over.clipboard === undefined
      ? { write: vi.fn(() => Promise.resolve()), writeText: vi.fn(() => Promise.resolve()) }
      : over.clipboard;
  installClipboard(clipboard);
  const windowOpen = vi.fn();
  vi.stubGlobal('open', windowOpen);
  const navigate = vi.fn();
  vi.stubGlobal('location', {
    /** @param {string} url */
    set href(url) {
      navigate(url);
    },
  });

  const { modal, ready } = initFeedback({
    getSessionId: () => (over.sessionId === undefined ? SESSION : over.sessionId),
    getTerminal: () => over.terminal ?? null,
  });
  // The boot is synchronous by contract; every test that cares about the
  // deployment's configuration waits for it here instead. `ready` covers both
  // reads, so a test that deliberately hangs one waits on its own signal.
  if (over.settle !== false && over.hangHealth !== true && over.panelsGate === undefined)
    await ready;
  return { modal, ready, reads, fetch: posts, clipboard, windowOpen, navigate };
}

/** Open the dialog by clicking the sidebar's Feedback row. */
function clickFeedbackButton() {
  qs(document, '#panel-feedback-btn').click();
}

/** The parsed body of the Nth POST. @param {any} fetchSpy @param {number} [n] */
function postedBody(fetchSpy, n = 0) {
  return JSON.parse(fetchSpy.mock.calls[n][1].body);
}

/** Type into the dialog's textarea. @param {string} value */
function typeReport(value) {
  const area = qs(document, '.feedback-modal-body .feedback-text', HTMLTextAreaElement);
  area.value = value;
  area.dispatchEvent(new Event('input', { bubbles: true }));
}

/** Select a delivery channel — `local`, `email` or a tracker's radio value. @param {string} channel */
function pickChannel(channel) {
  const radio = qs(
    document,
    `input[name="feedback-channel"][value="${channel}"]`,
    HTMLInputElement
  );
  radio.checked = true;
  radio.dispatchEvent(new Event('change', { bubbles: true }));
}

/** @returns {string[]} the channel radio values, in render order */
function channelValues() {
  return Array.from(document.querySelectorAll('input[name="feedback-channel"]')).map((node) =>
    node instanceof HTMLInputElement ? node.value : ''
  );
}

/** @returns {string[]} the channel radio captions, in render order */
function channelCaptions() {
  return Array.from(document.querySelectorAll('.feedback-channel-label')).map(
    (node) => node.textContent ?? ''
  );
}

/** Tick the session-context checkbox. */
function tickContext() {
  const box = qs(document, '.feedback-context-check', HTMLInputElement);
  box.checked = true;
  box.dispatchEvent(new Event('change', { bubbles: true }));
}

/** The dialog's notice line, or null while none has been created. */
function noticeText() {
  const line = document.querySelector('.feedback-notice');
  return line === null ? null : line.textContent;
}

// `any`, deliberately: this holds the whole spied boot environment, and typing
// it would mean restating every vitest spy shape for no assertion's benefit.
/** @type {any} */
let booted = null;

beforeEach(() => {
  booted = null;
  document.body.innerHTML = '';
});

afterEach(() => {
  // The modal registers itself in module state while open, and its Escape
  // handler lives on `document` — leaving one open would leak into the next
  // test and into the palette's arbitration.
  if (booted !== null) booted.modal.close();
  vi.unstubAllGlobals();
  restoreClipboard();
  delete window.__OSPREY_PREFIX__;
  delete document.documentElement.dataset.requests;
  document.body.innerHTML = '';
});

describe('documentation affordances', () => {
  test('the sidebar Docs anchor takes the configured docs_url', async () => {
    booted = await boot();

    expect(qs(document, '#panel-docs-link', HTMLAnchorElement).getAttribute('href')).toBe(DOCS_URL);
    expect(qs(document, '#panel-docs-link').hidden).toBe(false);
  });

  test('a blank docs_url leaves the anchor hidden and href-less', async () => {
    booted = await boot({ panels: { docs_url: '   ', feedback_trackers: [GH_TRACKER] } });

    expect(qs(document, '#panel-docs-link').hidden).toBe(true);
    expect(qs(document, '#panel-docs-link').hasAttribute('href')).toBe(false);
  });

  test('a failed config read hides the anchor without erroring', async () => {
    booted = await boot({ panels: null, health: null });

    expect(qs(document, '#panel-docs-link').hidden).toBe(true);
    // The dialog is still wired: a dead config read must not cost the operator
    // the Local channel, which needs no configuration at all.
    clickFeedbackButton();
    expect(document.querySelector('.feedback-modal-dialog')).not.toBeNull();
  });

  test('the sidebar Docs anchor keeps a relative docs_url relative', async () => {
    booted = await boot({ panels: { docs_url: '/docs/' } });

    expect(qs(document, '#panel-docs-link', HTMLAnchorElement).getAttribute('href')).toBe('/docs/');
  });
});

describe('terminal seam', () => {
  test("app.js passes terminal.js's live xterm accessor to the feedback boot", () => {
    const appJs = readFileSync(join(STATIC_DIR, 'js/app.js'), 'utf8');

    // The wiring itself is unreachable from a test (it runs on a
    // DOMContentLoaded that fired long before), and an unwired `getTerminal`
    // costs the scrollback silently — the send still succeeds, just emptier.
    expect(appJs).toMatch(/getTerminal:\s*getTerminalInstance/);
  });
});

describe('notice styling', () => {
  test('every notice kind is coloured, or a failure reads as a muted hint', () => {
    const css = readFileSync(join(STATIC_DIR, 'css/feedback-modal.css'), 'utf8');

    for (const [kind, token] of [
      ['success', '--color-success'],
      ['warning', '--color-warning'],
      ['error', '--color-error'],
    ]) {
      const rule = new RegExp(`\\.feedback-notice\\[data-kind="${kind}"\\][^}]*var\\(${token}\\)`);
      expect(css, `no ${kind} colour for .feedback-notice`).toMatch(rule);
    }
  });

  test('the shell links the dialog stylesheet, or the overlay never appears', () => {
    // The page links its own sheets as bundles; the sheets of a bundle are
    // listed where the app defines it.
    const app = readFileSync(join(STATIC_DIR, '../app.py'), 'utf8');
    const shell = app.match(/"shell": \(([^)]*)\)/)?.[1] ?? '';
    expect(shell).toContain('"/static/css/feedback-modal.css"');
    expect(indexHtml).toContain("stylesheet_bundle('shell')");
  });
});

describe('sidebar Feedback row', () => {
  test('clicking Feedback opens the dialog', async () => {
    booted = await boot();
    expect(document.querySelector('.feedback-modal-dialog')).toBeNull();

    clickFeedbackButton();

    expect(booted.modal.isOpen()).toBe(true);
    expect(document.querySelector('.feedback-modal-dialog')).not.toBeNull();
  });

  test('a hung config read still leaves the button live', async () => {
    // A hang is not a rejection: nothing would ever settle here. Registering
    // the click handler after the reads would leave the operator with a dead
    // button exactly when they most want to report something.
    booted = await boot({ settle: false });

    clickFeedbackButton();

    expect(booted.modal.isOpen()).toBe(true);
    expect(qs(document, '.feedback-send')).not.toBeNull();
  });

  test('the Local channel works before the config lands', async () => {
    booted = await boot({ settle: false });
    clickFeedbackButton();
    typeReport('cannot wait for config');

    qs(document, '.feedback-send').click();
    await vi.waitFor(() => expect(booted.fetch).toHaveBeenCalled());

    expect(postedBody(booted.fetch).text).toBe('cannot wait for config');
  });

  test('an outbound channel says the config is still loading, and opens nothing', async () => {
    booted = await boot({ settle: false });
    clickFeedbackButton();
    pickChannel('email');

    qs(document, '.feedback-open-channel').click();
    await vi.waitFor(() => expect(noticeText()).not.toBe(''));

    expect(noticeText()).toContain('Still reading');
    expect(booted.navigate).not.toHaveBeenCalled();
  });

  test('no tracker radio is offered before the config lands, and they appear in place once it does', async () => {
    // A tracker the page does not know yet cannot be rendered — there is no
    // label to caption it with — so the dialog opens with Local and Email and
    // grows the trackers the moment the read lands, without a reopen.
    /** @type {() => void} */
    let release = () => {};
    const panelsGate = new Promise((resolve) => {
      release = () => resolve(undefined);
    });
    booted = await boot({ panels: { feedback_trackers: [GL_TRACKER, GH_TRACKER] }, panelsGate });
    clickFeedbackButton();
    expect(channelValues()).toEqual(['local', 'email']);

    release();
    await booted.ready;

    expect(channelValues()).toEqual(['local', GL, GH, 'email']);
  });

  test('a hung /health does not withhold the outbound channels', async () => {
    // The two reads answer different questions and are applied separately.
    // /health is the read behind the auth gate, so tying the GitHub channel to
    // it would strand the operator on "still reading" over a version line.
    booted = await boot({ hangHealth: true });
    await vi.waitFor(() =>
      expect(qs(document, '#panel-docs-link', HTMLAnchorElement).getAttribute('href')).toBe(
        DOCS_URL
      )
    );
    booted.fetch.mockImplementation(() => new Promise(() => {}));
    clickFeedbackButton();
    typeReport('a report');
    pickChannel(GH);

    qs(document, '.feedback-open-channel').click();

    expect(booted.windowOpen).toHaveBeenCalledTimes(1);
    // The version line is simply missing, which is what a dropped metadata
    // value is supposed to look like.
    expect(decodeURIComponent(booted.windowOpen.mock.calls[0][0])).not.toContain('9.9.9');
  });

  test('a throwing config payload leaves `ready` resolved, not rejected', async () => {
    // "ready never rejects" is a documented contract, and the appliers touch
    // the DOM — so it has to hold by construction, not by luck. The console
    // line is the other half: swallowing this silently would hide a real bug.
    const logged = vi.spyOn(console, 'error').mockImplementation(() => {});
    try {
      booted = await boot({
        panels: {
          get docs_url() {
            throw new Error('boom');
          },
        },
      });

      await expect(booted.ready).resolves.toBeUndefined();
      expect(logged).toHaveBeenCalledWith('Feedback config failed to apply:', expect.any(Error));
    } finally {
      logged.mockRestore();
    }
  });

  test('the config reads are no-store GETs carrying an abort signal, or a hang never settles', async () => {
    booted = await boot();

    expect(booted.reads.mock.calls.map((/** @type {any[]} */ call) => call[0]).sort()).toEqual([
      '/api/panels',
      '/health',
    ]);
    for (const [, init] of booted.reads.mock.calls) {
      expect(init.cache).toBe('no-store');
      // happy-dom/Node both ship AbortSignal.timeout; the module falls back to
      // `undefined` only where the runtime has none.
      expect(init.signal).toBeInstanceOf(AbortSignal);
    }
  });

  test('the config reads go to the per-user mount', async () => {
    window.__OSPREY_PREFIX__ = '/u/alice';
    booted = await boot();

    expect(booted.reads.mock.calls.map((/** @type {any[]} */ call) => call[0]).sort()).toEqual([
      '/u/alice/api/panels',
      '/u/alice/health',
    ]);
  });

  test('the dialog reads the live session id', async () => {
    booted = await boot();
    clickFeedbackButton();

    expect(booted.modal.formState().sessionId).toBe(SESSION);
    expect(qs(document, '.feedback-context-check', HTMLInputElement).disabled).toBe(false);
  });
});

describe('where Requests are available', () => {
  afterEach(() => {
    stopRequests();
    delete document.documentElement.dataset.requests;
    setSessionSource({});
  });

  /** A count read answering `status`, switchable between reads. */
  function countReads() {
    const reads = { status: 200 };
    const fetch = vi.fn(async () => ({
      ok: reads.status === 200,
      status: reads.status,
      json: async () => ({ count: 0, newest: null }),
    }));
    return { reads, fetch };
  }

  test('the Feedback row is hidden while Requests answer, and back when they do not', async () => {
    booted = await boot({ requestsOffered: true });
    const feedback = qs(document, '#panel-feedback-btn');
    const requests = qs(document, '#panel-requests-btn');
    expect(feedback.hidden).toBe(false);
    expect(requests.hidden).toBe(true);

    const { reads, fetch } = countReads();
    const wired = initRequests({ fetch: /** @type {any} */ (fetch), pollMs: 60_000 });
    await wired.refresh();
    expect(feedback.hidden).toBe(true);
    expect(requests.hidden).toBe(false);

    reads.status = 404;
    await wired.refresh();
    expect(feedback.hidden).toBe(false);
    expect(requests.hidden).toBe(true);
  });

  test('a page stamped Requests-off keeps the Feedback row', async () => {
    document.documentElement.dataset.requests = 'off';
    booted = await boot();
    initRequests({ pollMs: 60_000 });
    expect(qs(document, '#panel-feedback-btn').hidden).toBe(false);
  });

  test("the Requests form's attach switch names this boot's session once it has a conversation", async () => {
    booted = await boot({ requestsOffered: true });
    const state = formState({ kind: 'problem', title: 'ORM panel freezes' });
    expect(state.held).toBeNull();
    expect(formBody(state)).not.toHaveProperty('session_key');
    state.held = true;
    expect(formBody(state)).toMatchObject({ attach_session: true, session_key: SESSION });
  });

  test('with no live session the Requests form attaches none', async () => {
    booted = await boot({ requestsOffered: true, sessionId: null });
    const body = formBody(formState({ kind: 'problem', title: 'ORM panel freezes' }));
    expect(body).not.toHaveProperty('session_key');
  });

  test('where the server offers Requests, no tracker channel is offered (CC-7)', async () => {
    booted = await boot({
      requestsOffered: true,
      panels: { feedback_trackers: [GL_TRACKER, GH_TRACKER], feedback_email: EMAIL },
    });
    clickFeedbackButton();
    expect(channelValues()).toEqual(['local', 'email']);
  });

  test('where the page says Requests are off, the tracker channels are offered', async () => {
    booted = await boot({ panels: { feedback_trackers: [GL_TRACKER, GH_TRACKER] } });
    clickFeedbackButton();
    expect(channelValues()).toEqual(['local', GL, GH, 'email']);
  });
});

describe('local send', () => {
  test('Send posts the form and shows the record id', async () => {
    booted = await boot();
    clickFeedbackButton();
    typeReport('the panel went blank');

    qs(document, '.feedback-send').click();
    await vi.waitFor(() => expect(noticeText()).toContain('fb-1'));

    expect(booted.fetch).toHaveBeenCalledTimes(1);
    expect(booted.fetch.mock.calls[0][0]).toBe('/api/feedback');
    expect(postedBody(booted.fetch)).toMatchObject({
      text: 'the panel went blank',
      channel: 'local',
      include_metadata: true,
      include_context: false,
    });
  });

  test('the notice line is a live region created before the request goes out', async () => {
    booted = await boot();
    clickFeedbackButton();

    qs(document, '.feedback-send').click();

    // Synchronously, with the POST still in flight.
    expect(qs(document, '.feedback-notice').getAttribute('role')).toBe('status');
    expect(noticeText()).toBe('');
    await vi.waitFor(() => expect(noticeText()).not.toBe(''));
    expect(qs(document, '.feedback-notice').dataset.kind).toBe('success');
  });

  test('a server error becomes an error notice, not a throw', async () => {
    booted = await boot({ response: jsonResponse({ detail: 'store is unwritable' }, 500) });
    clickFeedbackButton();

    qs(document, '.feedback-send').click();
    await vi.waitFor(() => expect(noticeText()).toBe('store is unwritable'));

    expect(qs(document, '.feedback-notice').dataset.kind).toBe('error');
  });
});

describe('session context', () => {
  test('a ticked context box sends the session id and the scrollback', async () => {
    booted = await boot({ terminal: fakeTerm(['first line', 'second line']) });
    clickFeedbackButton();
    typeReport('see the log');
    tickContext();

    qs(document, '.feedback-send').click();
    await vi.waitFor(() => expect(booted.fetch).toHaveBeenCalled());

    expect(postedBody(booted.fetch)).toMatchObject({
      include_context: true,
      session_id: SESSION,
      scrollback: 'first line\nsecond line',
    });
  });

  test('a deployment with no terminal to read still submits', async () => {
    booted = await boot({ terminal: null });
    clickFeedbackButton();
    tickContext();

    qs(document, '.feedback-send').click();
    await vi.waitFor(() => expect(booted.fetch).toHaveBeenCalled());

    expect(postedBody(booted.fetch).scrollback).toBe('');
  });

  test('Copy session context uses the record-less bundle endpoint', async () => {
    booted = await boot({
      response: jsonResponse({ bundle: 'BUNDLE' }),
      terminal: fakeTerm(['tail']),
    });
    clickFeedbackButton();
    typeReport('nötes');
    pickChannel(GH);
    tickContext();

    qs(document, '.feedback-copy-context').click();
    await vi.waitFor(() => expect(booted.fetch).toHaveBeenCalled());

    expect(booted.fetch.mock.calls[0][0]).toBe('/api/feedback/bundle');
    expect(postedBody(booted.fetch)).toMatchObject({
      session_id: SESSION,
      // UTF-8 bytes, not UTF-16 units: "nötes" is 5 characters and 6 bytes.
      text_len: 6,
      scrollback: 'tail',
    });
  });
});

describe('outbound channels', () => {
  test('the clipboard write and the issue tab are issued in the click turn', async () => {
    // A POST that never settles: everything asserted below therefore happened
    // before any response could have arrived.
    booted = await boot({ panels: { feedback_trackers: [GH_TRACKER] } });
    booted.fetch.mockImplementation(() => new Promise(() => {}));
    vi.stubGlobal(
      'ClipboardItem',
      class {
        /** @param {Record<string, unknown>} items */
        constructor(items) {
          this.items = items;
        }
      }
    );
    clickFeedbackButton();
    typeReport('crash on resize');
    pickChannel(GH);
    tickContext();

    qs(document, '.feedback-open-channel').click();

    // No `await` above this line — one microtask is already too late.
    expect(booted.clipboard.write).toHaveBeenCalledTimes(1);
    expect(booted.windowOpen).toHaveBeenCalledTimes(1);
    const [url, target, features] = booted.windowOpen.mock.calls[0];
    expect(url).toContain(`https://github.com/${REPO}/issues/new?`);
    // Pointer mode: the report travels on the clipboard, not in the URL.
    expect(url).not.toContain('crash%20on%20resize');
    expect(target).toBe('_blank');
    expect(features).toBe('noopener');
  });

  test('a full-mode send opens the draft without touching the clipboard', async () => {
    booted = await boot({ panels: { feedback_trackers: [GH_TRACKER] } });
    clickFeedbackButton();
    typeReport('crash on resize');
    pickChannel(GH);

    qs(document, '.feedback-open-channel').click();
    await vi.waitFor(() => expect(noticeText()).toContain('fb-1'));

    expect(booted.windowOpen).toHaveBeenCalledTimes(1);
    expect(booted.windowOpen.mock.calls[0][0]).toContain('crash%20on%20resize');
    expect(booted.clipboard.write).not.toHaveBeenCalled();
    expect(booted.clipboard.writeText).not.toHaveBeenCalled();
  });

  test('the email channel hands the draft to the browser, still in the turn', async () => {
    booted = await boot({ panels: { feedback_email: EMAIL } });
    booted.fetch.mockImplementation(() => new Promise(() => {}));
    clickFeedbackButton();
    typeReport('cannot log in');
    pickChannel('email');

    qs(document, '.feedback-open-channel').click();

    expect(booted.navigate).toHaveBeenCalledTimes(1);
    expect(booted.navigate.mock.calls[0][0]).toMatch(/^mailto:maintainers@example\.org\?/);
  });

  test('the prefilled body carries the deployment metadata block', async () => {
    booted = await boot();
    booted.fetch.mockImplementation(() => new Promise(() => {}));
    clickFeedbackButton();
    typeReport('a report');
    pickChannel(GH);

    qs(document, '.feedback-open-channel').click();

    const body = decodeURIComponent(booted.windowOpen.mock.calls[0][0]);
    expect(body).toContain('Deployment metadata');
    expect(body).toContain('9.9.9');
  });

  test('the prefilled body carries the deployment build facts', async () => {
    // Preset and channel-finder mode are what let a maintainer forward a
    // framework bug without anyone re-deriving what was running.
    booted = await boot({
      panels: {
        docs_url: DOCS_URL,
        feedback_trackers: [GH_TRACKER],
        feedback_deployment: {
          Preset: 'demo (a3f91c7d2e8b4f6a1c9…)',
          'Channel finder': 'hierarchical',
        },
      },
    });
    booted.fetch.mockImplementation(() => new Promise(() => {}));
    clickFeedbackButton();
    typeReport('a report');
    pickChannel(GH);

    qs(document, '.feedback-open-channel').click();

    const body = decodeURIComponent(booted.windowOpen.mock.calls[0][0]);
    expect(body).toContain('demo (a3f91c7d2e8b4f6a1c9…)');
    expect(body).toContain('hierarchical');
  });

  test('a configured deployment carries the escalation link', async () => {
    const escalate = 'https://github.com/als-apg/osprey/issues/new?title=x';
    booted = await boot({
      panels: {
        docs_url: DOCS_URL,
        feedback_trackers: [GH_TRACKER],
        feedback_escalation_url: escalate,
      },
    });
    booted.fetch.mockImplementation(() => new Promise(() => {}));
    clickFeedbackButton();
    typeReport('a report');
    pickChannel(GH);

    qs(document, '.feedback-open-channel').click();

    const body = decodeURIComponent(booted.windowOpen.mock.calls[0][0]);
    expect(body).toContain('Escalate to OSPREY');
    expect(body).toContain(escalate);
  });

  test('a deployment the project owns carries no escalation link', async () => {
    // The server sends "" for it, and an empty metadata value is dropped —
    // a link inviting a maintainer to forward a report to themselves is noise.
    booted = await boot({
      panels: { docs_url: DOCS_URL, feedback_trackers: [GH_TRACKER], feedback_escalation_url: '' },
    });
    booted.fetch.mockImplementation(() => new Promise(() => {}));
    clickFeedbackButton();
    typeReport('a report');
    pickChannel(GH);

    qs(document, '.feedback-open-channel').click();

    const body = decodeURIComponent(booted.windowOpen.mock.calls[0][0]);
    expect(body).not.toContain('Escalate to OSPREY');
  });

  test('an unusable build-facts payload is dropped, not printed', async () => {
    booted = await boot({
      panels: {
        docs_url: DOCS_URL,
        feedback_trackers: [GH_TRACKER],
        feedback_deployment: { Preset: { nested: 'object' }, 'Channel finder': 'graph' },
      },
    });
    booted.fetch.mockImplementation(() => new Promise(() => {}));
    clickFeedbackButton();
    typeReport('a report');
    pickChannel(GH);

    qs(document, '.feedback-open-channel').click();

    const body = decodeURIComponent(booted.windowOpen.mock.calls[0][0]);
    expect(body).not.toContain('[object Object]');
    expect(body).toContain('graph');
  });

  test('a tracker radio is captioned by the facility-authored label', async () => {
    booted = await boot({ panels: { feedback_trackers: [GL_TRACKER, GH_TRACKER] } });
    clickFeedbackButton();

    expect(channelValues()).toEqual(['local', GL, GH, 'email']);
    expect(channelCaptions()).toEqual(['Local', 'Facility GitLab', 'GitHub', 'Email']);
  });

  test('a GitLab tracker opens its /-/issues/new form and names itself in the record', async () => {
    booted = await boot({ panels: { feedback_trackers: [GL_TRACKER] } });
    clickFeedbackButton();
    typeReport('crash on resize');
    pickChannel(GL);

    qs(document, '.feedback-open-channel').click();

    expect(booted.windowOpen).toHaveBeenCalledTimes(1);
    const [url, target, features] = booted.windowOpen.mock.calls[0];
    expect(url.startsWith(`${GITLAB_URL}/-/issues/new?issue[title]=`)).toBe(true);
    expect(url).toContain('crash%20on%20resize');
    expect(target).toBe('_blank');
    expect(features).toBe('noopener');
    expect(postedBody(booted.fetch)).toMatchObject({ channel: 'gitlab', tracker: GITLAB_URL });
  });

  test('a malformed tracker entry from the server is skipped, the rest stand', async () => {
    booted = await boot({
      panels: {
        feedback_trackers: [
          { kind: 'github', label: 'no repo' },
          { kind: 'bitbucket', label: 'x', url: 'https://x' },
          'not an object',
          GL_TRACKER,
        ],
      },
    });
    clickFeedbackButton();

    expect(channelValues()).toEqual(['local', GL, 'email']);
  });

  test('an unreadable config says so, rather than asserting a blank posture', async () => {
    booted = await boot({ panels: null });
    clickFeedbackButton();
    pickChannel('email');

    qs(document, '.feedback-open-channel').click();
    await vi.waitFor(() => expect(noticeText()).not.toBe(''));

    // "no address is configured" would be a claim about the deployment that a
    // failed read cannot support.
    expect(noticeText()).toContain('Could not read');
    expect(booted.navigate).not.toHaveBeenCalled();
  });

  test('one action at a time — a double click sends once', async () => {
    booted = await boot();
    booted.fetch.mockImplementation(() => new Promise(() => {}));
    clickFeedbackButton();
    typeReport('a report');

    const send = qs(document, '.feedback-send', HTMLButtonElement);
    send.click();
    send.click();

    expect(booted.fetch).toHaveBeenCalledTimes(1);
    expect(send.disabled).toBe(true);
  });

  test('switching channel mid-flight does not buy a second submission', async () => {
    // The action row is rebuilt on every channel switch, with fresh enabled
    // buttons — so the greyed-out row cannot be the guard, only its face.
    booted = await boot();
    booted.fetch.mockImplementation(() => new Promise(() => {}));
    clickFeedbackButton();
    typeReport('a report');

    qs(document, '.feedback-send').click();
    pickChannel(GH);
    qs(document, '.feedback-open-channel').click();

    expect(booted.fetch).toHaveBeenCalledTimes(1);
    expect(booted.windowOpen).not.toHaveBeenCalled();
  });

  test('the action row comes back once the action settles', async () => {
    booted = await boot();
    clickFeedbackButton();

    qs(document, '.feedback-send').click();
    await vi.waitFor(() =>
      expect(qs(document, '.feedback-send', HTMLButtonElement).disabled).toBe(false)
    );

    qs(document, '.feedback-send').click();
    expect(booted.fetch).toHaveBeenCalledTimes(2);
  });

  test('the lock never re-enables a button the dialog means to withhold', async () => {
    // The inline copy button is disabled while there is no session to read.
    booted = await boot({ sessionId: null });
    clickFeedbackButton();
    typeReport('a report');
    pickChannel(GH);

    qs(document, '.feedback-open-channel').click();
    await vi.waitFor(() =>
      expect(qs(document, '.feedback-open-channel', HTMLButtonElement).disabled).toBe(false)
    );

    expect(qs(document, '.feedback-copy-context', HTMLButtonElement).disabled).toBe(true);
  });

  test('a refused clipboard falls back to a selectable payload', async () => {
    booted = await boot({ clipboard: {} });
    clickFeedbackButton();
    typeReport('a report');
    pickChannel(GH);
    tickContext();

    qs(document, '.feedback-open-channel').click();
    await vi.waitFor(() => expect(document.querySelector('.feedback-manual-copy')).not.toBeNull());

    const area = qs(document, '.feedback-manual-copy', HTMLTextAreaElement);
    expect(area.value).toBe('PAYLOAD');
    expect(area.readOnly).toBe(true);
    // The handoff still happened — a clipboard that refuses must not cost the
    // operator the issue tab.
    expect(booted.windowOpen).toHaveBeenCalledTimes(1);
  });

  test('a second action clears what the first one left behind', async () => {
    booted = await boot({ clipboard: {} });
    clickFeedbackButton();
    typeReport('a report');
    pickChannel(GH);
    tickContext();
    qs(document, '.feedback-open-channel').click();
    await vi.waitFor(() => expect(document.querySelector('.feedback-manual-copy')).not.toBeNull());

    pickChannel('local');
    qs(document, '.feedback-send').click();

    expect(document.querySelector('.feedback-manual-copy')).toBeNull();
    expect(noticeText()).toBe('');
  });
});
