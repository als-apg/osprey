// @ts-check
/**
 * The machine-state application's client: its URLs, bodies and refusals.
 *   npx vitest run tests/interfaces/channel_finder/machine-state-api.test.mjs
 */

import { afterEach, beforeEach, describe, expect, test, vi } from 'vitest';

import {
  deleteState,
  fetchComparison,
  fetchStates,
  fetchStatus,
  markReference,
  saveState,
  unmarkReference,
} from '../../../src/osprey/interfaces/channel_finder/static/js/machine-state-api.js';

const MOUNT = '/u/a/panel/machine-state';

beforeEach(() => {
  window.history.replaceState(null, '', '/u/a/panel/channel-finder/');
});

afterEach(() => {
  vi.unstubAllGlobals();
  window.history.replaceState(null, '', '/');
});

/**
 * Answer every request with `body`: a string as it is, anything else as JSON.
 * @param {unknown} body
 * @param {{ status?: number, type?: string }} [opts]
 */
function answer(body, { status = 200, type } = {}) {
  const text = typeof body === 'string' ? body : JSON.stringify(body);
  const headers = {
    'Content-Type': type ?? (typeof body === 'string' ? 'text/plain' : 'application/json'),
  };
  const fetchMock = vi.fn(async () => new Response(text, { status, headers }));
  vi.stubGlobal('fetch', fetchMock);
  return fetchMock;
}

/** @param {import('vitest').Mock} fetchMock */
function onlyCall(fetchMock) {
  expect(fetchMock).toHaveBeenCalledTimes(1);
  const [url, opts] = /** @type {any[]} */ (fetchMock.mock.calls[0]);
  return { url: new URL(String(url), 'http://host'), opts };
}

describe('reads', () => {
  test('the status and the saved states', async () => {
    const status = answer({ available: true });
    expect(await fetchStatus()).toEqual({ available: true });
    expect(onlyCall(status).url.pathname).toBe(`${MOUNT}/api/status`);

    const states = answer([{ id: 's1' }]);
    expect(await fetchStates()).toEqual([{ id: 's1' }]);
    expect(onlyCall(states).url.pathname).toBe(`${MOUNT}/api/states`);
  });

  test('a comparison repeats each system and keeps the offset of a time', async () => {
    const fetchMock = answer({ rows: [] });
    await fetchComparison({
      a: 'now',
      b: 'at:2026-01-05T09:31:00+01:00',
      systems: ['Magnets & coils', 'RF'],
    });
    const { url } = onlyCall(fetchMock);
    expect(url.pathname).toBe(`${MOUNT}/api/compare`);
    expect([...url.searchParams]).toEqual([
      ['a', 'now'],
      ['b', 'at:2026-01-05T09:31:00+01:00'],
      ['system', 'Magnets & coils'],
      ['system', 'RF'],
    ]);
  });

  test('a comparison of the whole list names no system', async () => {
    const fetchMock = answer({ rows: [] });
    await fetchComparison({ a: 'reference', b: 'state:s1' });
    expect(onlyCall(fetchMock).url.searchParams.has('system')).toBe(false);
  });

  test('an aborted read is reported as aborted', async () => {
    const stop = new AbortController();
    vi.stubGlobal(
      'fetch',
      vi.fn(async (/** @type {string} */ _url, /** @type {RequestInit} */ opts) => {
        opts.signal?.throwIfAborted();
      })
    );
    stop.abort();
    await expect(fetchStatus(stop.signal)).rejects.toMatchObject({ name: 'AbortError' });
  });
});

describe('writes', () => {
  /** @param {import('vitest').Mock} fetchMock */
  function posted(fetchMock) {
    const { url, opts } = onlyCall(fetchMock);
    expect(opts.method).toBe('POST');
    expect(opts.headers['Content-Type']).toBe('application/json');
    return { path: url.pathname, body: JSON.parse(opts.body) };
  }

  test('a save of now states no time', async () => {
    const fetchMock = answer({ id: 's1', missing_count: 2 });
    expect(await saveState({ name: 'Morning', comment: '' })).toEqual({
      id: 's1',
      missing_count: 2,
    });
    expect(posted(fetchMock)).toEqual({
      path: `${MOUNT}/api/states`,
      body: { name: 'Morning', comment: '' },
    });
  });

  test('a save of a past moment states it', async () => {
    const fetchMock = answer({ id: 's1' });
    await saveState({ name: 'Before', comment: 'c', at: '2026-01-05T08:00:00+00:00' });
    expect(posted(fetchMock).body).toEqual({
      name: 'Before',
      comment: 'c',
      at: '2026-01-05T08:00:00+00:00',
    });
  });

  test('marking and unmarking the reference, and deleting', async () => {
    const marked = answer({ ok: true });
    expect(await markReference('s1')).toBeUndefined();
    expect(posted(marked)).toEqual({ path: `${MOUNT}/api/reference`, body: { id: 's1' } });

    const unmarked = answer({ ok: true });
    expect(await unmarkReference('s1')).toBeUndefined();
    expect(posted(unmarked)).toEqual({
      path: `${MOUNT}/api/reference`,
      body: { id: 's1', marked: false },
    });

    const deleted = answer('');
    expect(await deleteState('s1')).toBeUndefined();
    expect(posted(deleted)).toEqual({ path: `${MOUNT}/api/delete`, body: { id: 's1' } });
  });
});

describe('refusals', () => {
  test("the backend's sentence", async () => {
    const detail = 'no reference is marked; name a state or a time';
    answer({ detail }, { status: 409 });
    await expect(fetchComparison({ a: 'now', b: 'reference' })).rejects.toMatchObject({
      name: 'ApiError',
      status: 409,
      message: detail,
    });
  });

  test("the proxy's plain-text refusal of an unarmed login", async () => {
    const text = "POST refused: login 'a' does not arm application 'machine-state' for writes";
    answer(text, { status: 403 });
    await expect(deleteState('s1')).rejects.toMatchObject({ status: 403, message: text });
  });

  test('a detail that is no sentence is shown as it came', async () => {
    const body = { detail: [{ msg: 'field required' }] };
    answer(body, { status: 422 });
    await expect(fetchStates()).rejects.toMatchObject({
      status: 422,
      message: JSON.stringify(body),
    });
  });

  test('an empty refusal states its status', async () => {
    answer('', { status: 404 });
    await expect(fetchStates()).rejects.toMatchObject({ status: 404, message: 'HTTP 404' });
  });
});

describe('no answer', () => {
  test("the proxy's 502 is the service not answering", async () => {
    answer('Upstream connection failed: All connection attempts failed', { status: 502 });
    await expect(fetchStatus()).rejects.toMatchObject({
      status: 502,
      message: 'The machine-state service does not answer.',
    });
  });

  test("a terminal that is not there is not the service's silence", async () => {
    const terminal = 'The web terminal does not answer.';
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')));
    await expect(fetchStatus()).rejects.toMatchObject({ status: 0, message: terminal });

    for (const status of [502, 503]) {
      answer('<!doctype html><title>Starting</title>', { status, type: 'text/html' });
      await expect(fetchStatus()).rejects.toMatchObject({ status, message: terminal });
    }
  });

  test('a login that has ended', async () => {
    const message = 'The login has ended. Reload the page to sign in.';
    answer('<html>401 Authorization Required</html>', { status: 401, type: 'text/html' });
    await expect(fetchStatus()).rejects.toMatchObject({ status: 401, message });

    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ type: 'opaqueredirect', status: 0 }));
    await expect(fetchStatus()).rejects.toMatchObject({ status: 401, message });
  });

  test('a page in place of an answer', async () => {
    answer('<!doctype html>', { type: 'text/html' });
    await expect(fetchStatus()).rejects.toMatchObject({
      status: 200,
      message: "The machine-state service's answer cannot be read.",
    });
  });

  test('a page without the web terminal asks nobody', async () => {
    window.history.replaceState(null, '', '/');
    const fetchMock = answer({});
    await expect(fetchStatus()).rejects.toMatchObject({
      message: 'Machine states need the web terminal.',
    });
    expect(fetchMock).not.toHaveBeenCalled();
  });
});
