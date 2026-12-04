// @ts-check
/**
 * Unit tests for the programs' section of the control-target popover
 * (write-authorization-panel.js):
 *   npx vitest run tests/interfaces/web_terminal/write-authorization-panel.test.mjs
 *
 * The render function is pure: a listing in, an element out. These tests hand
 * it the route's payloads and check what the section lists — the requests
 * waiting on this login, each with Review, and the authorizations in force,
 * each with Revoke unless it is self-issued — and which handler each control
 * runs. Review hands the request to the popover, which opens the review
 * dialog (write-request-review.test.mjs pins the dialog). The wired section is
 * driven against a stubbed fetch, to pin the routes it reads and posts to.
 */

import { afterEach, beforeEach, describe, expect, test, vi } from 'vitest';

import {
  PROGRAMS_API,
  SELF_ISSUED_SENTENCE,
  programsSection,
  refreshPrograms,
  renderPrograms,
  resetPrograms,
} from '../../../src/osprey/interfaces/web_terminal/static/js/write-authorization-panel.js';

const ID = '0123456789abcdef0123456789abcdef';
const GRANT = 'fedcba9876543210fedcba9876543210';

/** A pending request, as GET /api/terminal/write-authorizations lists it. */
const requestOf = (/** @type {object} */ o = {}) => ({
  id: ID,
  holder: 'optimizer',
  target: 'standin',
  label: 'run-42',
  completion: 'apply_best',
  steps: 12,
  lease_s: 30,
  expires_at: '2026-11-03T08:00:00+00:00',
  expires_in_s: 7080,
  channels: [{ address: 'SR:A', min: 1, max: 9 }],
  ...o,
});

const handlers = () => ({ onReview: vi.fn(), onRevoke: vi.fn() });

describe('the section', () => {
  test('is absent with nothing pending and nothing held', () => {
    expect(renderPrograms({ requests: [], authorizations: [] }, null, handlers())).toBeNull();
    expect(renderPrograms(null, null, handlers())).toBeNull();
  });

  test('lists pending requests with Review and authorizations in force with Revoke', () => {
    const spies = handlers();
    const node = renderPrograms(
      /** @type {any} */ ({
        requests: [requestOf()],
        authorizations: [
          {
            id: GRANT,
            holder: 'optimizer',
            target: 'standin',
            label: 'run-41',
            steps: 5,
            used: 2,
            expires_at: 'later',
            expires_in_s: 600,
            in_force: true,
          },
          {
            id: 'x'.repeat(32),
            holder: 'old',
            target: 'va',
            label: '',
            steps: 1,
            expires_at: 'then',
            in_force: false,
          },
        ],
      }),
      null,
      spies
    );
    expect(node).not.toBeNull();
    const section = /** @type {HTMLElement} */ (node);
    expect(section.querySelectorAll('.wa-request')).toHaveLength(1);
    const asked = /** @type {HTMLElement} */ (section.querySelector('.wa-request .wa-what'));
    expect(asked.querySelector('.wa-what-main')?.textContent).toBe(
      'Optimizer asks for 12 writes on standin'
    );
    expect(asked.querySelector('.wa-what-sub')?.textContent).toBe('run-42');
    expect(section.querySelectorAll('.wa-held')).toHaveLength(1);
    const held = /** @type {HTMLElement} */ (section.querySelector('.wa-held .wa-what'));
    expect(held.querySelector('.wa-what-main')?.textContent).toBe(
      'Optimizer may write 5 times on standin'
    );
    expect(held.querySelector('.wa-what-sub')?.textContent).toBe(
      'run-41 · 2/5 used · ends in 10 min'
    );
    expect(held.title).toBe('run-41 · Expires later');
    expect(section.querySelector('.wa-review')?.classList.contains('osprey-btn')).toBe(true);
    /** @type {HTMLButtonElement} */ (section.querySelector('.wa-review')).click();
    expect(spies.onReview).toHaveBeenCalledWith(ID);
    /** @type {HTMLButtonElement} */ (section.querySelector('.wa-revoke')).click();
    expect(spies.onRevoke).toHaveBeenCalledWith(GRANT);
  });

  test('a line names the machine as its row does and leaves the ids out of the label', () => {
    const label = 'va_horizontal_orbit optimization (f05ba78b-41ff-4fac-9b59-d92d09d4376c)';
    const section = /** @type {HTMLElement} */ (
      renderPrograms(
        /** @type {any} */ ({
          requests: [requestOf({ target: 'va', label, steps: 1 })],
          authorizations: [],
        }),
        null,
        handlers(),
        (target) => (target === 'va' ? 'Simulator' : target)
      )
    );
    const asked = /** @type {HTMLElement} */ (section.querySelector('.wa-what'));
    expect(asked.querySelector('.wa-what-main')?.textContent).toBe(
      'Optimizer asks for 1 write on Simulator'
    );
    expect(asked.querySelector('.wa-what-sub')?.textContent).toBe(
      'va_horizontal_orbit optimization'
    );
    // The whole label, id included, stays one hover away.
    expect(asked.title).toBe(label);
  });

  test('no card in the section: reviewing is the dialog’s', () => {
    const section = /** @type {HTMLElement} */ (
      renderPrograms(
        /** @type {any} */ ({ requests: [requestOf()], authorizations: [] }),
        null,
        handlers()
      )
    );
    expect(section.querySelector('.wa-card, .wa-approve')).toBeNull();
  });

  test('a self-issued authorization is listed without Revoke and says how it ends', () => {
    const node = /** @type {HTMLElement} */ (
      renderPrograms(
        /** @type {any} */ ({
          requests: [],
          authorizations: [
            {
              id: GRANT,
              holder: 'tuning-scripts',
              target: 'standin',
              label: 'scan',
              steps: 50,
              expires_at: 'later',
              in_force: true,
              self_issued: true,
              revocable: false,
            },
          ],
        }),
        null,
        handlers()
      )
    );
    const line = /** @type {HTMLElement} */ (node.querySelector('.wa-held'));
    expect(line.dataset.selfIssued).toBe('true');
    expect(line.querySelector('.wa-revoke')).toBeNull();
    expect(line.querySelector('.wa-self-issued')?.textContent).toBe(SELF_ISSUED_SENTENCE);
    expect(SELF_ISSUED_SENTENCE).toContain('away from allowed');
  });
});

describe('the wired section', () => {
  /** @type {Array<{url: string, method: string, body: any}>} */
  let calls = [];
  /**
   * What the revoke route answers, beside the id.
   * @type {{revoked: boolean, reason?: string, phrase?: string}}
   */
  let revokeAnswer = { revoked: true };

  beforeEach(() => {
    calls = [];
    revokeAnswer = { revoked: true };
    resetPrograms();
    vi.stubGlobal(
      'fetch',
      vi.fn(async (/** @type {string} */ url, /** @type {RequestInit} */ init = {}) => {
        const method = init.method ?? 'GET';
        calls.push({ url, method, body: init.body ? JSON.parse(String(init.body)) : null });
        const body =
          url.endsWith(PROGRAMS_API) && method === 'GET'
            ? {
                requests: [requestOf()],
                authorizations: [
                  {
                    id: GRANT,
                    holder: 'optimizer',
                    target: 'standin',
                    label: '',
                    steps: 5,
                    expires_at: 'later',
                    in_force: true,
                  },
                ],
              }
            : { id: GRANT, ...revokeAnswer };
        return { ok: true, status: 200, json: async () => body };
      })
    );
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    resetPrograms();
  });

  test('Review hands the request id to the popover and reads nothing itself', async () => {
    await refreshPrograms();
    const review = vi.fn();
    const section = /** @type {HTMLElement} */ (programsSection('sess', vi.fn(), review));
    const before = calls.length;
    /** @type {HTMLButtonElement} */ (section.querySelector('.wa-review')).click();
    expect(review).toHaveBeenCalledWith(ID);
    expect(calls).toHaveLength(before);
  });

  /** Click Revoke on the listed authorization; the section as it reads after. */
  const revokeAndRead = async () => {
    await refreshPrograms();
    const rerender = vi.fn();
    const section = /** @type {HTMLElement} */ (programsSection('sess', rerender, vi.fn()));
    /** @type {HTMLButtonElement} */ (section.querySelector('.wa-revoke')).click();
    await vi.waitFor(() => expect(rerender).toHaveBeenCalled());
    return /** @type {HTMLElement} */ (programsSection('sess', rerender, vi.fn()));
  };

  test.each([
    [true, 'Revoked: its next write is refused.'],
    [false, 'Already stopped.'],
  ])('Revoke posts with the session and reads the answer (revoked %s)', async (answer, said) => {
    revokeAnswer = { revoked: answer };
    const after = await revokeAndRead();
    const post = calls.find((c) => c.method === 'POST');
    expect(post?.url).toContain(`${PROGRAMS_API}/${GRANT}/revoke`);
    expect(post?.body).toEqual({ session_id: 'sess' });
    expect(after.querySelector('.wa-status')?.textContent).toBe(said);
  });

  test('Revoke on a declined request says who declined it, not that it was stopped', async () => {
    revokeAnswer = { revoked: false, reason: 'already_answered', phrase: 'Declined by alice.' };
    const after = await revokeAndRead();
    expect(after.querySelector('.wa-status')?.textContent).toBe('Declined by alice.');
  });

  test("the route's sentence is shown as text, never as markup", async () => {
    const phrase = 'Declined by <img src=x onerror="alert(1)">.';
    revokeAnswer = { revoked: false, reason: 'already_answered', phrase };
    const after = await revokeAndRead();
    const status = /** @type {HTMLElement} */ (after.querySelector('.wa-status'));
    expect(status.textContent).toBe(phrase);
    expect(status.querySelector('img')).toBeNull();
  });

  test('a read the popover closed under does not bring the listing back', async () => {
    /** @type {(() => void)|null} */
    let release = null;
    vi.stubGlobal(
      'fetch',
      vi.fn(
        () =>
          new Promise((resolve) => {
            release = () =>
              resolve({
                ok: true,
                status: 200,
                json: async () => ({ requests: [requestOf()], authorizations: [] }),
              });
          })
      )
    );
    const read = refreshPrograms();
    await vi.waitFor(() => expect(release).not.toBeNull());
    resetPrograms();
    /** @type {any} */ (release)();
    await read;
    expect(programsSection('sess', vi.fn(), vi.fn())).toBeNull();
  });
});
