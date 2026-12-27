/**
 * Tests for the list of environments (environment-list.js) on a stand-in for
 * the dialog's frame: what can be done with each origin and by whom; what is
 * said before the list is read, when it cannot be and when it is empty; the
 * questions before a copy and a delete, and where a refusal shows. What the
 * dialog sends to the service is in environment-form.test.mjs.
 */

import { afterEach, describe, expect, test, vi } from 'vitest';

import { listPage } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/environment-list.js';

/** @param {string} name  @param {Record<string, unknown>} [over] */
const info = (name, over = {}) => ({
  id: `id-${name}`,
  revision: 'r1',
  name,
  display_name: '',
  valid: true,
  error: null,
  source: 'stored',
  ...over,
});

const LIST = [
  info('injector', { display_name: 'Injector steering' }),
  info('filed', { id: 'filed', source: 'file' }),
  info('coded', { id: 'coded', source: 'plugin', revision: null }),
  info('broken', { valid: false, error: 'the name is also used by a file' }),
];
const ADMIN = { admin: true, admins: ['ann'], reason: null };

const $ = (/** @type {string} */ sel) => {
  const node = document.querySelector(sel);
  if (!node) throw new Error(`nothing at ${sel}`);
  return /** @type {HTMLElement & HTMLInputElement} */ (node);
};
const entry = (/** @type {string} */ name) => $(`[data-environment="${name}"]`);
const buttons = (/** @type {string} */ name) =>
  Array.from(entry(name).querySelectorAll('button'), (b) => b.textContent);

/** The state a page is updated with: the listing and this session's rights. */
const state = (
  /** @type {any[]|null} */ list,
  /** @type {any} */ rights = ADMIN,
  /** @type {string|null} */ error = null
) => /** @type {any} */ ({ environments: { list, error }, rights });

/** @param {any} [first]  the first state, or none @param {any} [note] */
function open(first = state(LIST), note) {
  const body = document.body.appendChild(document.createElement('div'));
  const foot = document.body.appendChild(document.createElement('div'));
  const actions = {
    copyEnvironment: vi.fn(),
    deleteEnvironment: vi.fn(),
    loadCatalog: vi.fn(async () => {}),
  };
  const frame = {
    body,
    foot,
    actions,
    title: vi.fn(),
    close: vi.fn(),
    list: vi.fn(),
    form: vi.fn(),
  };
  const page = listPage(/** @type {any} */ (frame), note);
  page.update(first);
  return { page, frame, actions, body, foot };
}

/** Let an answered action land. */
const flush = () => new Promise((resolve) => setTimeout(resolve));

afterEach(() => document.body.replaceChildren());

describe('an entry', () => {
  test('offers what can be done with its origin, and says why it cannot be used', () => {
    open();
    expect(buttons('injector')).toEqual(['Change', 'Copy', 'Delete']);
    expect(buttons('filed')).toEqual(['Copy']);
    expect(buttons('coded')).toEqual(['Copy']);
    expect(buttons('broken')).toEqual(['Change', 'Delete']);
    expect(entry('broken').textContent).toContain('also used by a file');
  });

  test('shows its display name, with its own name and origin under it', () => {
    open();
    expect(entry('injector').querySelector('.opt-pick-label')?.textContent).toBe(
      'Injector steering'
    );
    expect(entry('injector').querySelector('.opt-pick-sub')?.textContent).toBe(
      'injector · made in the panel'
    );
    expect(entry('filed').querySelector('.opt-pick-sub')?.textContent).toBe('from a file');
    expect($('#opt-env-change-0').getAttribute('aria-label')).toBe('Change Injector steering');
  });

  test('without admin rights is read only, and the list says who can change it', () => {
    const { body, foot } = open(state(LIST, { admin: false, admins: ['ann'], reason: null }));
    expect(document.querySelectorAll('[data-environment] button')).toHaveLength(0);
    expect(foot.querySelector('#opt-env-new')).toBeNull();
    expect(body.textContent).toContain('ann');
  });

  test('is opened for a change, and a new one from the foot', () => {
    const { frame } = open();
    $('#opt-env-change-0').click();
    expect(frame.form).toHaveBeenLastCalledWith(LIST[0]);
    $('#opt-env-new').click();
    expect(frame.form).toHaveBeenLastCalledWith(null);
  });
});

describe('the list', () => {
  test('is waited for, and is empty only once it was read', () => {
    const { page, body } = open(state(null));
    expect(body.textContent).toContain('Reading the environments');
    expect(body.textContent).not.toContain('No environment exists yet');
    page.update(state([]));
    expect(body.textContent).toContain('No environment exists yet');
  });

  test('that cannot be read says so and can be read again; what was read stays', () => {
    const { page, actions, body } = open(state(null, ADMIN, 'service down'));
    expect($('[data-notice="unread"]').textContent).toContain('service down');
    expect(body.textContent).not.toContain('No environment exists yet');
    $('#opt-env-reread').click();
    expect(actions.loadCatalog).toHaveBeenCalledOnce();
    page.update(state(LIST, ADMIN, 'service down'));
    expect(document.querySelectorAll('[data-environment]')).toHaveLength(4);
    expect($('[data-notice="unread"]')).toBeTruthy();
  });

  test('is not drawn again by a poll that changes nothing, nor after it was left', () => {
    const { page, body } = open();
    const drawn = entry('injector');
    page.update(state([...LIST]));
    expect(entry('injector')).toBe(drawn);
    page.end();
    page.update(state([]));
    expect(body.contains(drawn)).toBe(true);
  });

  test('starts with the note of the page before it', () => {
    open(state(LIST), { tone: 'warn', text: 'Saved “x”.', lines: ['X did not answer'] });
    expect($('[data-notice="environment"]').textContent).toBe('Saved “x”.X did not answer');
  });
});

describe('a copy', () => {
  test('asks for a name, and opens with what it leaves out', async () => {
    const { frame, actions } = open();
    const made = info('second');
    actions.copyEnvironment.mockResolvedValue({
      ok: true,
      data: { environment: made, left_out: ['its machine checks'] },
    });
    $('#opt-env-copy-0').click();
    expect(document.activeElement).toBe($('#opt-env-copy'));
    $('#opt-env-copy').value = ' second ';
    $('#opt-env-copy').dispatchEvent(new Event('input'));
    $('#opt-env-copy').dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter' }));
    await flush();
    expect(actions.copyEnvironment).toHaveBeenCalledExactlyOnceWith('injector', 'second');
    expect(frame.form).toHaveBeenCalledExactlyOnceWith(made, {
      tone: 'warn',
      text: 'Copied from “Injector steering”.',
      lines: ['Not copied: its machine checks'],
    });
  });

  test('that is refused keeps the name typed and says why at its entry', async () => {
    const { frame, actions } = open();
    actions.copyEnvironment.mockResolvedValue({ ok: false, issues: ['the name is taken'] });
    $('#opt-env-copy-2').click();
    $('#opt-env-copy').value = 'filed';
    $('#opt-env-copy').dispatchEvent(new Event('input'));
    $('#opt-env-copy-go').click();
    expect($('#opt-env-copy-go').disabled).toBe(true);
    await flush();
    expect(frame.form).not.toHaveBeenCalled();
    expect(entry('coded').querySelector('.opt-field-issue')?.textContent).toBe('the name is taken');
    expect($('#opt-env-copy').value).toBe('filed');
    expect($('#opt-env-copy-go').disabled).toBe(false);
  });

  test('answered after the page was left opens nothing', async () => {
    const { page, frame, actions } = open();
    actions.copyEnvironment.mockResolvedValue({ ok: true, data: { environment: info('second') } });
    $('#opt-env-copy-0').click();
    $('#opt-env-copy-go').click();
    page.end();
    await flush();
    expect(frame.form).not.toHaveBeenCalled();
  });
});

describe('a delete', () => {
  test('asks first; cancelled, it sends nothing', () => {
    const { actions } = open();
    $('#opt-env-delete-0').click();
    expect(entry('injector').textContent).toContain('Delete it?');
    expect(document.activeElement).toBe($('#opt-env-keep'));
    $('#opt-env-keep').click();
    expect(document.querySelector('#opt-env-delete')).toBeNull();
    expect(actions.deleteEnvironment).not.toHaveBeenCalled();
  });

  test('is over the revision that was listed, and is said once it is done', async () => {
    const { actions } = open();
    actions.deleteEnvironment.mockResolvedValue({ ok: true, data: null });
    $('#opt-env-delete-0').click();
    $('#opt-env-delete').click();
    await flush();
    expect(actions.deleteEnvironment).toHaveBeenCalledExactlyOnceWith('id-injector', 'r1');
    expect($('[data-notice="environment"]').textContent).toBe('Deleted “Injector steering”.');
    expect(document.querySelector('#opt-env-delete')).toBeNull();
  });

  test('that another change is in the way of says so', async () => {
    const { actions } = open();
    actions.deleteEnvironment.mockResolvedValue(null);
    $('#opt-env-delete-0').click();
    $('#opt-env-delete').click();
    await flush();
    expect(entry('injector').querySelector('.opt-field-issue')?.textContent).toContain(
      'Another change is under way'
    );
  });
});
