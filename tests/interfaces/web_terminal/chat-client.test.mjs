// @ts-check
/**
 * Unit tests for the chat SSE transport (chat-client.js):
 *   npx vitest run tests/interfaces/web_terminal/chat-client.test.mjs
 *
 * The module is pure networking — no DOM — so every test drives it through a
 * stubbed global `fetch`. The streaming tests build a fake `Response` whose
 * body yields caller-chosen string chunks; the core surface under test is that
 * a `data: {json}\n\n` frame split across two reads is buffered and delivered
 * exactly once, that heartbeat comments are ignored, and that a frame the
 * server marks `ends_turn` ends the turn.
 *
 * Module isolation: `vi.resetModules()` + a fresh dynamic import per test. The
 * module holds no cross-call state, but this keeps each test hermetic.
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

/** @type {typeof import('../../../src/osprey/interfaces/web_terminal/static/js/chat-client.js')} */
let chat;

beforeEach(async () => {
  vi.resetModules();
  chat = await import('../../../src/osprey/interfaces/web_terminal/static/js/chat-client.js');
});

afterEach(() => {
  vi.unstubAllGlobals();
  delete window.__OSPREY_PREFIX__;
});

/**
 * Build a fake streaming `Response` that emits *chunks* (strings) in order,
 * one per `read()`, then signals done.
 * @param {string[]} chunks
 * @param {{ ok?: boolean, status?: number, statusText?: string }} [opts]
 */
function streamResponse(chunks, opts = {}) {
  const { ok = true, status = 200, statusText = 'OK' } = opts;
  const encoder = new TextEncoder();
  let i = 0;
  const reader = {
    read: vi.fn(async () => {
      if (i < chunks.length) return { value: encoder.encode(chunks[i++]), done: false };
      return { value: undefined, done: true };
    }),
    cancel: vi.fn(async () => {}),
  };
  return { ok, status, statusText, body: { getReader: () => reader }, reader };
}

/** SSE-encode a JSON event as a single `data: {...}\n\n` frame. */
function frame(/** @type {object} */ obj) {
  return `data: ${JSON.stringify(obj)}\n\n`;
}

/**
 * Collecting callbacks. `handlers` is the ChatCallbacks object passed to the
 * transport (only functions, so it satisfies the index signature); `events`
 * records every event `onEvent` sees; `onClose`/`onError` are the spies.
 */
function collector() {
  /** @type {any[]} */
  const events = [];
  const onClose = vi.fn();
  const onError = vi.fn();
  /** @type {import('../../../src/osprey/interfaces/web_terminal/static/js/chat-client.js').ChatCallbacks} */
  const handlers = {
    onEvent: (/** @type {any} */ e) => events.push(e),
    onClose,
    onError,
  };
  return { events, handlers, onClose, onError };
}

describe('sendPrompt: request shape', () => {
  test('POSTs prompt + chat_id as JSON to /api/chat?stream=true with the abort signal', async () => {
    const fetchMock = vi.fn(async () =>
      streamResponse([frame({ type: 'result', ends_turn: true, is_error: false })])
    );
    vi.stubGlobal('fetch', fetchMock);

    const cb = collector();
    const handle = chat.sendPrompt('chat-7', 'hello there', cb.handlers);
    await vi.waitFor(() => expect(cb.onClose).toHaveBeenCalledTimes(1));

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = /** @type {[string, any]} */ (
      /** @type {unknown} */ (fetchMock.mock.calls[0])
    );
    expect(url).toBe('/api/chat?stream=true');
    expect(init.method).toBe('POST');
    expect(init.headers).toEqual({ 'Content-Type': 'application/json' });
    expect(JSON.parse(init.body)).toEqual({ prompt: 'hello there', chat_id: 'chat-7' });
    expect(init.signal).toBeInstanceOf(AbortSignal);
    expect(handle.aborted).toBe(false);
  });
});

describe('sendPrompt: frame parsing and dispatch', () => {
  test('dispatches a single frame to onEvent and its per-type handler', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        streamResponse([
          frame({ type: 'text', content: 'hi' }),
          frame({ type: 'result', ends_turn: true }),
        ])
      )
    );

    const cb = collector();
    const onText = vi.fn();
    chat.sendPrompt('c', 'p', { ...cb.handlers, text: onText });
    await vi.waitFor(() => expect(cb.onClose).toHaveBeenCalledTimes(1));

    expect(cb.events.map((e) => e.type)).toEqual(['text', 'result']);
    expect(onText).toHaveBeenCalledTimes(1);
    expect(onText).toHaveBeenCalledWith({ type: 'text', content: 'hi' });
  });

  test('buffers a frame split across two reads and delivers it once', async () => {
    const whole = frame({ type: 'text', content: 'split-across-reads' });
    const cut = Math.floor(whole.length / 2);
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        streamResponse([
          whole.slice(0, cut),
          whole.slice(cut),
          frame({ type: 'result', ends_turn: true }),
        ])
      )
    );

    const cb = collector();
    chat.sendPrompt('c', 'p', cb.handlers);
    await vi.waitFor(() => expect(cb.onClose).toHaveBeenCalledTimes(1));

    const texts = cb.events.filter((e) => e.type === 'text');
    expect(texts).toEqual([{ type: 'text', content: 'split-across-reads' }]);
  });

  test('splits multiple frames delivered in a single chunk', async () => {
    const combined =
      frame({ type: 'session_reset' }) +
      frame({ type: 'thinking' }) +
      frame({ type: 'text', content: 'a' }) +
      frame({ type: 'result', ends_turn: true });
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => streamResponse([combined]))
    );

    const cb = collector();
    chat.sendPrompt('c', 'p', cb.handlers);
    await vi.waitFor(() => expect(cb.onClose).toHaveBeenCalledTimes(1));

    expect(cb.events.map((e) => e.type)).toEqual(['session_reset', 'thinking', 'text', 'result']);
  });

  test('ignores `: heartbeat` comment lines', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        streamResponse([
          ': heartbeat\n\n',
          frame({ type: 'text', content: 'x' }),
          ': heartbeat\n\n',
          frame({ type: 'result', ends_turn: true }),
        ])
      )
    );

    const cb = collector();
    chat.sendPrompt('c', 'p', cb.handlers);
    await vi.waitFor(() => expect(cb.onClose).toHaveBeenCalledTimes(1));

    expect(cb.events.map((e) => e.type)).toEqual(['text', 'result']);
  });

  test('joins multi-line data fields before parsing', async () => {
    const raw =
      'data: {"type":"text",\ndata: "content":"multi"}\n\n' +
      frame({ type: 'result', ends_turn: true });
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => streamResponse([raw]))
    );

    const cb = collector();
    chat.sendPrompt('c', 'p', cb.handlers);
    await vi.waitFor(() => expect(cb.onClose).toHaveBeenCalledTimes(1));

    expect(cb.events[0]).toEqual({ type: 'text', content: 'multi' });
  });
});

describe('sendPrompt: terminal conditions', () => {
  test('a result event ends the turn and closes', async () => {
    const response = streamResponse([
      frame({ type: 'text', content: 'a' }),
      frame({ type: 'result', ends_turn: true, is_error: false }),
      frame({ type: 'text', content: 'after-terminal' }),
    ]);
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => response)
    );

    const cb = collector();
    chat.sendPrompt('c', 'p', cb.handlers);
    await vi.waitFor(() => expect(cb.onClose).toHaveBeenCalledTimes(1));

    // Nothing past the terminal `result` is dispatched.
    expect(cb.events.map((e) => e.type)).toEqual(['text', 'result']);
    expect(cb.onError).not.toHaveBeenCalled();
    expect(response.reader.cancel).toHaveBeenCalled();
  });

  test('an error the server marks as ending the turn ends it', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        streamResponse([
          frame({ type: 'error', ends_turn: true, error_type: 'TimeoutError', message: 'boom' }),
          frame({ type: 'text', content: 'never' }),
        ])
      )
    );

    const cb = collector();
    const onError = vi.fn();
    chat.sendPrompt('c', 'p', { ...cb.handlers, error: onError });
    await vi.waitFor(() => expect(cb.onClose).toHaveBeenCalledTimes(1));

    // The server error is delivered by type, then the turn stops.
    expect(cb.events.map((e) => e.type)).toEqual(['error']);
    expect(onError).toHaveBeenCalledWith({
      type: 'error',
      ends_turn: true,
      error_type: 'TimeoutError',
      message: 'boom',
    });
    // Transport onError is NOT fired for a server error event.
    expect(cb.onError).not.toHaveBeenCalled();
  });

  test('an AssistantMessageError is surfaced but does not end the turn', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        streamResponse([
          frame({ type: 'error', error_type: 'AssistantMessageError', message: 'partial' }),
          frame({ type: 'text', content: 'continues' }),
          frame({ type: 'result', ends_turn: true }),
        ])
      )
    );

    const cb = collector();
    chat.sendPrompt('c', 'p', cb.handlers);
    await vi.waitFor(() => expect(cb.onClose).toHaveBeenCalledTimes(1));

    expect(cb.events.map((e) => e.type)).toEqual(['error', 'text', 'result']);
  });
});

describe('sendPrompt: transport failures', () => {
  test('a non-2xx status reports onError and closes', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        streamResponse([], { ok: false, status: 503, statusText: 'Service Unavailable' })
      )
    );

    const cb = collector();
    chat.sendPrompt('c', 'p', cb.handlers);
    await vi.waitFor(() => expect(cb.onClose).toHaveBeenCalledTimes(1));

    expect(cb.onError).toHaveBeenCalledTimes(1);
    expect(cb.onError.mock.calls[0][0]).toBeInstanceOf(Error);
    expect(cb.onError.mock.calls[0][0].message).toBe('HTTP 503: Service Unavailable');
    // A body-less rejection still carries its status; the slug is simply empty.
    expect(cb.onError.mock.calls[0][0].status).toBe(503);
    expect(cb.onError.mock.calls[0][0].slug).toBe('');
  });

  test('a rejection body carries its detail.error slug to the caller', async () => {
    // Two 409s from this endpoint mean opposite things to the operator, and
    // only the slug separates them — the controller keys its copy on it.
    const body = {
      detail: { error: 'chat_terminated', message: 'send the prompt again' },
    };
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => ({
        ...streamResponse([], { ok: false, status: 409, statusText: 'Conflict' }),
        json: async () => body,
      }))
    );

    const cb = collector();
    chat.sendPrompt('c', 'p', cb.handlers);
    await vi.waitFor(() => expect(cb.onClose).toHaveBeenCalledTimes(1));

    const err = cb.onError.mock.calls[0][0];
    expect(err.status).toBe(409);
    expect(err.slug).toBe('chat_terminated');
    expect(err.message).toBe('HTTP 409: Conflict');
  });

  test('a refused command carries the command it names', async () => {
    const body = {
      detail: { error: 'command_not_available', command: 'login', message: 'not here' },
    };
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => ({
        ...streamResponse([], { ok: false, status: 400, statusText: 'Bad Request' }),
        json: async () => body,
      }))
    );

    const cb = collector();
    chat.sendPrompt('c', '/login', cb.handlers);
    await vi.waitFor(() => expect(cb.onClose).toHaveBeenCalledTimes(1));

    const err = cb.onError.mock.calls[0][0];
    expect(err.slug).toBe('command_not_available');
    expect(err.command).toBe('login');
  });

  test('a non-JSON rejection body is not itself a failure', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => ({
        ...streamResponse([], { ok: false, status: 502, statusText: 'Bad Gateway' }),
        json: async () => {
          throw new SyntaxError('Unexpected token <');
        },
      }))
    );

    const cb = collector();
    chat.sendPrompt('c', 'p', cb.handlers);
    await vi.waitFor(() => expect(cb.onClose).toHaveBeenCalledTimes(1));

    expect(cb.onError).toHaveBeenCalledTimes(1);
    expect(cb.onError.mock.calls[0][0].status).toBe(502);
    expect(cb.onError.mock.calls[0][0].slug).toBe('');
  });

  test('a 204 closes the turn without reporting an error', async () => {
    // The server abandoned the request; there is no body to stream, and a
    // missing body is not the transport failure it would be on a 200.
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => ({ ok: true, status: 204, statusText: 'No Content', body: null }))
    );

    const cb = collector();
    chat.sendPrompt('c', 'p', cb.handlers);
    await vi.waitFor(() => expect(cb.onClose).toHaveBeenCalledTimes(1));

    expect(cb.onError).not.toHaveBeenCalled();
    expect(cb.events).toEqual([]);
  });

  test('a rejected fetch reports onError and closes', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => {
        throw new Error('network down');
      })
    );

    const cb = collector();
    chat.sendPrompt('c', 'p', cb.handlers);
    await vi.waitFor(() => expect(cb.onClose).toHaveBeenCalledTimes(1));

    expect(cb.onError).toHaveBeenCalledTimes(1);
    expect(cb.onError.mock.calls[0][0].message).toBe('network down');
  });

  test('a malformed frame reports onError', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => streamResponse(['data: {not json}\n\n']))
    );

    const cb = collector();
    chat.sendPrompt('c', 'p', cb.handlers);
    await vi.waitFor(() => expect(cb.onClose).toHaveBeenCalledTimes(1));

    expect(cb.onError).toHaveBeenCalledTimes(1);
    expect(cb.onError.mock.calls[0][0]).toBeInstanceOf(Error);
  });

  test('onClose fires exactly once even on a terminal-then-end stream', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => streamResponse([frame({ type: 'result', ends_turn: true })]))
    );

    const cb = collector();
    chat.sendPrompt('c', 'p', cb.handlers);
    await vi.waitFor(() => expect(cb.onClose).toHaveBeenCalledTimes(1));
    // Give any stray microtasks a chance to double-fire.
    await new Promise((r) => setTimeout(r, 0));
    expect(cb.onClose).toHaveBeenCalledTimes(1);
  });
});

describe('sendPrompt: abort', () => {
  test('aborting is silent — onClose fires, onError does not, aborted flips true', async () => {
    // A reader whose read() blocks until the fetch signal aborts, then rejects
    // with an AbortError, mirroring a real fetch body under AbortController.
    const fetchMock = vi.fn(async (/** @type {string} */ _url, /** @type {any} */ init) => {
      /** @type {AbortSignal} */
      const signal = init.signal;
      const reader = {
        read: () =>
          new Promise((_resolve, reject) => {
            const fail = () => {
              const err = new Error('aborted');
              err.name = 'AbortError';
              reject(err);
            };
            if (signal.aborted) fail();
            else signal.addEventListener('abort', fail);
          }),
        cancel: vi.fn(async () => {}),
      };
      return { ok: true, status: 200, statusText: 'OK', body: { getReader: () => reader } };
    });
    vi.stubGlobal('fetch', fetchMock);

    const cb = collector();
    const handle = chat.sendPrompt('c', 'p', cb.handlers);
    expect(handle.aborted).toBe(false);
    handle.abort();

    await vi.waitFor(() => expect(cb.onClose).toHaveBeenCalledTimes(1));
    expect(handle.aborted).toBe(true);
    expect(cb.onError).not.toHaveBeenCalled();
  });
});

describe('interrupt', () => {
  test('POSTs to /api/chat/{id}/interrupt with the id encoded', async () => {
    const fetchMock = vi.fn(async () => ({ ok: true, status: 200, statusText: 'OK' }));
    vi.stubGlobal('fetch', fetchMock);

    await chat.interrupt('chat/1', { turn: 12 });
    expect(firstUrl(fetchMock)).toBe('/api/chat/chat%2F1/interrupt');
    expect(firstInit(fetchMock).method).toBe('POST');
    // Queued messages are held back, and the turn to stop is named.
    expect(JSON.parse(firstInit(fetchMock).body)).toEqual({ send_queued: false, turn: 12 });
  });

  test('throws on a non-2xx status', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => ({ ok: false, status: 404, statusText: 'Not Found' }))
    );
    await expect(chat.interrupt('c')).rejects.toThrow('HTTP 404: Not Found');
  });

  test('an interrupt the agent did not take rejects with the reason', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        jsonResponse({ detail: { error: 'interrupt_failed' } }, { ok: false, status: 502 })
      )
    );
    await expect(chat.interrupt('c')).rejects.toMatchObject({
      status: 502,
      slug: 'interrupt_failed',
    });
  });

  test('a caller that gives up ends the request', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(
        (_url, init) =>
          new Promise((_resolve, reject) => {
            init.signal.addEventListener('abort', () => reject(init.signal.reason));
          })
      )
    );
    const giveUp = new AbortController();
    const asked = chat.interrupt('c', { signal: giveUp.signal });
    giveUp.abort();
    await expect(asked).rejects.toMatchObject({ name: 'AbortError' });
  });
});

/**
 * Build a fake non-streaming `Response` carrying *body* as its JSON.
 * @param {any} body
 * @param {{ ok?: boolean, status?: number, statusText?: string }} [opts]
 */
function jsonResponse(body, opts = {}) {
  const { ok = true, status = 200, statusText = 'OK' } = opts;
  return { ok, status, statusText, json: async () => body };
}

/** The URL of the first call made to *fetchMock*. */
function firstUrl(/** @type {any} */ fetchMock) {
  return fetchMock.mock.calls[0][0];
}

/** The `init` of the first call made to *fetchMock*. */
function firstInit(/** @type {any} */ fetchMock) {
  return fetchMock.mock.calls[0][1];
}

describe('requestHandoff: request shape', () => {
  test('POSTs to /api/session/{key}/handoff and resolves the state envelope', async () => {
    const fetchMock = vi.fn(async () => jsonResponse({ state: 'ready', session_id: 'k-1' }));
    vi.stubGlobal('fetch', fetchMock);

    const result = await chat.requestHandoff('k-1');

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(firstUrl(fetchMock)).toBe('/api/session/k-1/handoff');
    const init = firstInit(fetchMock);
    expect(init.method).toBe('POST');
    expect(init.headers).toEqual({ 'Content-Type': 'application/json' });
    expect(JSON.parse(init.body)).toEqual({ to: 'chat', interrupt: false, end_started: false });
    expect(result).toEqual({ state: 'ready', session_id: 'k-1' });
  });

  test('forwards interrupt: true when the operator cuts a running turn', async () => {
    const fetchMock = vi.fn(async () => jsonResponse({ state: 'ready', session_id: 'k' }));
    vi.stubGlobal('fetch', fetchMock);

    await chat.requestHandoff('k', { interrupt: true });
    expect(JSON.parse(firstInit(fetchMock).body)).toEqual({
      to: 'chat',
      interrupt: true,
      end_started: false,
    });
  });

  test('forwards end_started: true when the operator agrees to end started commands', async () => {
    const fetchMock = vi.fn(async () => jsonResponse({ state: 'ready', session_id: 'k' }));
    vi.stubGlobal('fetch', fetchMock);

    await chat.requestHandoff('k', { endStarted: true });
    expect(JSON.parse(firstInit(fetchMock).body)).toEqual({
      to: 'chat',
      interrupt: false,
      end_started: true,
    });
  });

  test('applies the multi-user prefix and encodes the key', async () => {
    window.__OSPREY_PREFIX__ = '/u/alice';
    const fetchMock = vi.fn(async () => jsonResponse({ state: 'ready', session_id: 'a/b' }));
    vi.stubGlobal('fetch', fetchMock);

    await chat.requestHandoff('a/b');
    expect(firstUrl(fetchMock)).toBe('/u/alice/api/session/a%2Fb/handoff');
  });

  test('resolves null on a 204 — the request was abandoned server-side', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => ({
        ok: true,
        status: 204,
        statusText: 'No Content',
        json: async () => {
          throw new SyntaxError('Unexpected end of JSON input');
        },
      }))
    );

    await expect(chat.requestHandoff('k')).resolves.toBeNull();
  });

  test('adds no timeout of its own — no signal unless the caller passes one', async () => {
    const fetchMock = vi.fn(async () => jsonResponse({ state: 'ready', session_id: 'k' }));
    vi.stubGlobal('fetch', fetchMock);

    await chat.requestHandoff('k');
    expect(firstInit(fetchMock).signal).toBeUndefined();
  });
});

describe('requestHandoff: abort', () => {
  test("passes the caller's signal through to fetch", async () => {
    const fetchMock = vi.fn(async () => jsonResponse({ state: 'ready', session_id: 'k' }));
    vi.stubGlobal('fetch', fetchMock);
    const controller = new AbortController();

    await chat.requestHandoff('k', { signal: controller.signal });
    expect(firstInit(fetchMock).signal).toBe(controller.signal);
  });

  test('aborting the signal rejects the pending hand-off', async () => {
    // A fetch that never settles on its own, mirroring a hand-off waiting on a
    // long terminal turn: only the signal ends it.
    vi.stubGlobal(
      'fetch',
      vi.fn(
        (/** @type {string} */ _url, /** @type {any} */ init) =>
          new Promise((_resolve, reject) => {
            /** @type {AbortSignal} */
            const signal = init.signal;
            const fail = () => {
              const err = new Error('aborted');
              err.name = 'AbortError';
              reject(err);
            };
            if (signal.aborted) fail();
            else signal.addEventListener('abort', fail);
          })
      )
    );
    const controller = new AbortController();

    const pending = chat.requestHandoff('k', { signal: controller.signal });
    controller.abort();
    await expect(pending).rejects.toThrow('aborted');
  });
});

describe('requestHandoff: rejection slugs', () => {
  test.each([
    [409, 'Conflict', 'session_attached_elsewhere'],
    [429, 'Too Many Requests', 'chat_capacity'],
    [503, 'Service Unavailable', 'shutting_down'],
  ])('%i carries status and the detail.error slug', async (status, statusText, slug) => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        jsonResponse({ detail: { error: slug } }, { ok: false, status, statusText })
      )
    );

    const err = await chat.requestHandoff('k').catch((e) => e);
    expect(err).toBeInstanceOf(Error);
    expect(err.status).toBe(status);
    expect(err.slug).toBe(slug);
    expect(err.message).toBe(`HTTP ${status}: ${statusText}`);
  });

  test('a started-commands refusal carries the commands it lists', async () => {
    const commands = [{ label: 'magnet_scan.py', command: 'python magnet_scan.py' }];
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        jsonResponse(
          { detail: { error: 'handoff_started_commands', message: 'm', commands } },
          { ok: false, status: 409, statusText: 'Conflict' }
        )
      )
    );

    const err = await chat.requestHandoff('k').catch((e) => e);
    expect(err.slug).toBe('handoff_started_commands');
    expect(err.commands).toEqual(commands);
  });

  test('a started-commands refusal that could not read the list says so', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        jsonResponse(
          {
            detail: {
              error: 'handoff_started_commands',
              message: 'm',
              commands: [],
              unread: true,
            },
          },
          { ok: false, status: 409, statusText: 'Conflict' }
        )
      )
    );

    const err = await chat.requestHandoff('k').catch((e) => e);
    expect(err.slug).toBe('handoff_started_commands');
    expect(err.commands).toEqual([]);
    expect(err.unread).toBe(true);
  });

  test('a refusal without a list carries no commands', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        jsonResponse(
          { detail: { error: 'session_attached_elsewhere' } },
          { ok: false, status: 409, statusText: 'Conflict' }
        )
      )
    );

    const err = await chat.requestHandoff('k').catch((e) => e);
    expect(err.commands).toBeUndefined();
    expect(err.unread).toBeUndefined();
  });
});

describe('fetchHistory', () => {
  test('GETs the full transcript, agent events included, for the key and returns its turns', async () => {
    const turns = [
      { role: 'user', content: 'hi', timestamp: '2026-09-05T00:00:00Z' },
      { role: 'assistant', content: 'hello' },
    ];
    const fetchMock = vi.fn(async () => jsonResponse({ turns, count: turns.length }));
    vi.stubGlobal('fetch', fetchMock);

    await expect(chat.fetchHistory('k-1')).resolves.toEqual(turns);
    expect(fetchMock).toHaveBeenCalledWith('/api/session-chat?session_id=k-1&full=1&events=1', {
      cache: 'no-store',
    });
  });

  test("hands each agent turn's thinking events to the renderer untouched", async () => {
    // The chat chat's thinking summary is drawn from these events, an
    // omitted (empty) block included: the renderer, not the transport, decides
    // that an empty block draws nothing.
    const turns = [
      { role: 'user', content: 'why?' },
      {
        role: 'assistant',
        content: 'because',
        events: [
          { type: 'thinking', content: 'reasoning' },
          { type: 'thinking', content: '' },
          { type: 'text', content: 'because' },
          { type: 'result', ends_turn: true, is_error: false, duration_ms: 900 },
        ],
      },
    ];
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => jsonResponse({ turns, count: turns.length }))
    );

    const got = await chat.fetchHistory('k');
    expect(got).toEqual(turns);
    expect(got[1].events?.filter((e) => e.type === 'thinking').map((e) => e.content)).toEqual([
      'reasoning',
      '',
    ]);
  });

  test('applies the multi-user prefix and encodes the key', async () => {
    window.__OSPREY_PREFIX__ = '/u/alice';
    const fetchMock = vi.fn(async () => jsonResponse({ turns: [], count: 0 }));
    vi.stubGlobal('fetch', fetchMock);

    await chat.fetchHistory('a/b');
    expect(firstUrl(fetchMock)).toBe('/u/alice/api/session-chat?session_id=a%2Fb&full=1&events=1');
  });

  test('a body without turns yields an empty list', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => jsonResponse({ count: 0 }))
    );
    await expect(chat.fetchHistory('k')).resolves.toEqual([]);
  });

  test('a non-2xx status rejects with the status and slug', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        jsonResponse(
          { detail: { error: 'session_unknown' } },
          {
            ok: false,
            status: 404,
            statusText: 'Not Found',
          }
        )
      )
    );

    const err = await chat.fetchHistory('k').catch((e) => e);
    expect(err.status).toBe(404);
    expect(err.slug).toBe('session_unknown');
  });
});

describe('fetchCommands', () => {
  test('GETs the slash commands through the prefix and returns them', async () => {
    window.__OSPREY_PREFIX__ = '/u/a';
    const commands = [
      { name: 'diagnose', description: 'Investigate failures', argument_hint: '', kind: 'skill' },
    ];
    const fetchMock = vi.fn(async () => jsonResponse({ commands }));
    vi.stubGlobal('fetch', fetchMock);

    await expect(chat.fetchCommands()).resolves.toEqual(commands);
    expect(firstUrl(fetchMock)).toBe('/u/a/api/chat/commands');
  });

  test('a body without an array yields an empty list', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => jsonResponse({ commands: null }))
    );
    await expect(chat.fetchCommands()).resolves.toEqual([]);
  });

  test('a non-2xx status rejects', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => jsonResponse({}, { ok: false, status: 500, statusText: 'Server Error' }))
    );
    await expect(chat.fetchCommands()).rejects.toThrow();
  });
});

describe('fetchMcpServers', () => {
  test('GETs the MCP servers through the prefix and returns them', async () => {
    window.__OSPREY_PREFIX__ = '/u/a';
    const servers = [{ name: 'controls', tool_count: 3, tools: [], error: null }];
    const fetchMock = vi.fn(async () => jsonResponse(servers));
    vi.stubGlobal('fetch', fetchMock);

    await expect(chat.fetchMcpServers()).resolves.toEqual(servers);
    expect(firstUrl(fetchMock)).toBe('/u/a/api/mcp-servers');
  });

  test('a body that is not an array yields an empty list', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => jsonResponse({}))
    );
    await expect(chat.fetchMcpServers()).resolves.toEqual([]);
  });
});

describe('followChat', () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  test('a 204 (no agent yet) waits the slow interval before asking again', async () => {
    vi.useFakeTimers();
    const fetchMock = vi.fn(async () => ({ ok: true, status: 204, body: null }));
    vi.stubGlobal('fetch', fetchMock);
    const onEvent = vi.fn();

    const feed = chat.followChat('c', { onEvent });
    await vi.advanceTimersByTimeAsync(9999);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(1);
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(onEvent).not.toHaveBeenCalled();
    feed.close();
  });

  test('each 204 tells the caller that no agent runs for the chat', async () => {
    vi.useFakeTimers();
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => ({ ok: true, status: 204, body: null }))
    );
    const onNoAgent = vi.fn();

    const feed = chat.followChat('c', { onEvent: vi.fn(), onNoAgent });
    await vi.advanceTimersByTimeAsync(0);
    expect(onNoAgent).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(10000);
    expect(onNoAgent).toHaveBeenCalledTimes(2);
    // The server named no model.
    expect(onNoAgent).toHaveBeenLastCalledWith(null);
    feed.close();
  });

  test('a 204 passes on the model the server names for the chat', async () => {
    vi.useFakeTimers();
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => ({
        ok: true,
        status: 204,
        body: null,
        headers: new Headers({ [chat.CHAT_MODEL_HEADER]: 'claude-sonnet-4-5' }),
      }))
    );
    const onNoAgent = vi.fn();

    const feed = chat.followChat('c', { onEvent: vi.fn(), onNoAgent });
    await vi.advanceTimersByTimeAsync(0);
    expect(onNoAgent).toHaveBeenCalledWith('claude-sonnet-4-5');
    feed.close();
  });

  test('a feed that answers says nothing about a missing agent', async () => {
    vi.useFakeTimers();
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        streamResponse([frame({ type: 'hello', seq: 0, in_flight: false, pending: [] })])
      )
    );
    const onEvent = vi.fn();
    const onNoAgent = vi.fn();

    const feed = chat.followChat('c', { onEvent, onNoAgent });
    await vi.advanceTimersByTimeAsync(0);
    expect(onEvent).toHaveBeenCalledWith(expect.objectContaining({ type: 'hello' }));
    expect(onNoAgent).not.toHaveBeenCalled();
    feed.close();
  });

  test('a dropped connection retries sooner than a 204', async () => {
    vi.useFakeTimers();
    const fetchMock = vi.fn(async () => {
      throw new TypeError('network down');
    });
    vi.stubGlobal('fetch', fetchMock);

    const feed = chat.followChat('c', { onEvent: vi.fn() });
    await vi.advanceTimersByTimeAsync(1000);
    expect(fetchMock).toHaveBeenCalledTimes(2);
    feed.close();
  });

  test('close aborts the open connection and a 204 that lands after close is not reported', async () => {
    vi.useFakeTimers();
    /** @type {AbortSignal[]} */
    const signals = [];
    /** @type {(value: any) => void} */
    let answer = () => {};
    const fetchMock = vi.fn(
      (/** @type {string} */ _url, /** @type {any} */ init) =>
        new Promise((resolve) => {
          signals.push(init.signal);
          answer = resolve;
        })
    );
    vi.stubGlobal('fetch', fetchMock);
    const onNoAgent = vi.fn();

    const feed = chat.followChat('c', { onEvent: vi.fn(), onNoAgent });
    await vi.advanceTimersByTimeAsync(0);
    expect(signals).toHaveLength(1);
    feed.close();
    expect(signals[0].aborted).toBe(true);

    answer({ ok: true, status: 204, body: null });
    await vi.advanceTimersByTimeAsync(10000);
    expect(onNoAgent).not.toHaveBeenCalled();
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  test("a reconnect aborts the previous connection's signal", async () => {
    vi.useFakeTimers();
    /** @type {AbortSignal[]} */
    const signals = [];
    const fetchMock = vi.fn(async (/** @type {string} */ _url, /** @type {any} */ init) => {
      signals.push(init.signal);
      if (signals.length === 1) throw new TypeError('network down');
      return new Promise(() => {});
    });
    vi.stubGlobal('fetch', fetchMock);

    const feed = chat.followChat('c', { onEvent: vi.fn() });
    await vi.advanceTimersByTimeAsync(1000);
    expect(signals).toHaveLength(2);
    expect(signals[0].aborted).toBe(true);
    expect(signals[1].aborted).toBe(false);
    feed.close();
    expect(signals[1].aborted).toBe(true);
  });
});

describe('the queue', () => {
  const item = { id: 'm-1', text: 'and the tunes?', state: 'queued' };

  test('a prompt the server queued behind a running turn is reported, then the send closes', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => jsonResponse({ queued: item }, { status: 202 }))
    );
    const { events, handlers, onClose, onError } = collector();
    const onQueued = vi.fn();

    chat.sendPrompt('c', 'and the tunes?', { ...handlers, onQueued });
    await vi.waitFor(() => expect(onClose).toHaveBeenCalledTimes(1));

    expect(onQueued).toHaveBeenCalledWith(item);
    expect(events).toEqual([]);
    expect(onError).not.toHaveBeenCalled();
  });

  test('queuePrompt asks for the queue alone and returns the queued message', async () => {
    const fetchMock = vi.fn(async () => jsonResponse({ queued: item }, { status: 202 }));
    vi.stubGlobal('fetch', fetchMock);

    await expect(chat.queuePrompt('c-1', 'and the tunes?')).resolves.toEqual(item);

    expect(firstUrl(fetchMock)).toBe('/api/chat?stream=true');
    expect(JSON.parse(firstInit(fetchMock).body)).toEqual({
      prompt: 'and the tunes?',
      chat_id: 'c-1',
      queue_only: true,
    });
  });

  test('queuePrompt rejects with the refusal slug when no turn runs', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        jsonResponse({ detail: { error: 'no_turn_running' } }, { ok: false, status: 409 })
      )
    );

    await expect(chat.queuePrompt('c', 'x')).rejects.toMatchObject({
      status: 409,
      slug: 'no_turn_running',
    });
  });

  test('fetchQueue returns the queue, oldest first', async () => {
    const held = { id: 'm-2', text: 'second', state: 'held' };
    const fetchMock = vi.fn(async () => jsonResponse({ items: [item, held] }));
    vi.stubGlobal('fetch', fetchMock);

    await expect(chat.fetchQueue('chat/1')).resolves.toEqual([item, held]);
    expect(firstUrl(fetchMock)).toBe('/api/chat/chat%2F1/queue');
  });

  test('takeBackQueued deletes the one message and returns it', async () => {
    const fetchMock = vi.fn(async () => jsonResponse({ item }));
    vi.stubGlobal('fetch', fetchMock);

    await expect(chat.takeBackQueued('chat/1', 'm/1')).resolves.toEqual(item);
    expect(fetchMock).toHaveBeenCalledWith('/api/chat/chat%2F1/queue/m%2F1', { method: 'DELETE' });
  });

  test('takeBackQueued rejects with not_queued once the agent has the message', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        jsonResponse({ detail: { error: 'not_queued' } }, { ok: false, status: 404 })
      )
    );

    await expect(chat.takeBackQueued('c', 'm-1')).rejects.toMatchObject({
      status: 404,
      slug: 'not_queued',
    });
  });

  test('interrupt asks for the queue to be answered next only when told to', async () => {
    const fetchMock = vi.fn(async () => ({ ok: true, status: 204, statusText: 'No Content' }));
    vi.stubGlobal('fetch', fetchMock);

    await chat.interrupt('c', { sendQueued: true });

    expect(firstUrl(fetchMock)).toBe('/api/chat/c/interrupt');
    expect(JSON.parse(firstInit(fetchMock).body)).toEqual({ send_queued: true, turn: null });
  });
});
