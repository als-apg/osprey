// @ts-check
/**
 * The list of environments, a page of their dialog (environment-form.js):
 * every environment with where it comes from, and why one cannot be used. An
 * admin can make, change, copy and delete; anyone else reads who can. An
 * environment from a file or a plugin is only copied.
 *
 * @module environment-list
 */

import { renderState } from '/design-system/js/panel-state.js';
import { noteNode } from './environment-fields.js';
import { whoCanChange } from './environment-model.js';
import { banner, button, issueLine, redraw } from './form-parts.js';
import { h } from './hyperscript.js';

/**
 * @typedef {import('./store.js').State} State
 * @typedef {import('./environment-fields.js').Note} Note
 * @typedef {import('./environment-form.js').Frame} Frame
 * @typedef {import('./environment-form.js').Page} Page
 */

/** @type {Record<string, string>} */
const ORIGINS = { stored: 'made in the panel', file: 'from a file', plugin: 'from a plugin' };

/**
 * The list of environments.
 *
 * @param {Frame} frame
 * @param {Note} [note]
 * @returns {Page}
 */
export function listPage(frame, note) {
  const { actions, body, foot } = frame;
  frame.title('Environments');
  /** @type {State|null} */
  let latest = null;
  let drawn = '';
  let alive = true;
  let busy = false;
  /** The entry asked about: its place in the list, and what is asked. */
  /** @type {{ at: string, ask: 'copy'|'delete', name: string }|null} */
  let asked = null;
  /** @type {string[]} */
  let refused = [];

  /** @param {typeof asked} next */
  function ask(next) {
    asked = next;
    refused = [];
    draw();
    if (next)
      document.getElementById(next.ask === 'copy' ? 'opt-env-copy' : 'opt-env-keep')?.focus();
  }

  /**
   * @param {Promise<import('./api-client.js').ApiResult|null>} sent
   * @param {(data: any) => void} done
   */
  async function change(sent, done) {
    busy = true;
    refused = [];
    draw();
    const answer = await sent;
    if (!alive) return;
    busy = false;
    if (answer?.ok) return done(answer.data);
    refused = answer ? answer.issues : ['Another change is under way.'];
    draw();
  }

  /** @param {any} e  @param {string} name */
  function copy(e, name) {
    void change(actions.copyEnvironment(e.name, name.trim()), (data) => {
      const lines = (data.left_out || []).map((/** @type {string} */ t) => `Not copied: ${t}`);
      const text = `Copied from “${e.display_name || e.name}”.`;
      frame.form(data.environment, { tone: lines.length ? 'warn' : 'ok', text, lines });
    });
  }

  /** @param {any} e */
  function remove(e) {
    void change(actions.deleteEnvironment(e.id, e.revision), () => {
      note = { tone: 'ok', text: `Deleted “${e.display_name || e.name}”.`, lines: [] };
      ask(null);
    });
  }

  /** The question under an entry: the name of a copy, or whether to delete. */
  function question(/** @type {any} */ e) {
    if (!asked) return null;
    const current = asked;
    const cancel = button('opt-env-keep', 'Cancel', () => ask(null), { disabled: busy });
    if (current.ask === 'delete') {
      return h(
        'div',
        { class: 'opt-env-ask' },
        h('span', { class: 'opt-text', text: 'Delete it? Its past results stay readable.' }),
        cancel,
        button('opt-env-delete', 'Delete', () => remove(e), { kind: 'danger sm', disabled: busy })
      );
    }
    const input = h('input', {
      class: 'osprey-field-input sm',
      id: 'opt-env-copy',
      type: 'text',
      'aria-label': 'Name of the copy',
      placeholder: 'Name of the copy',
      autocomplete: 'off',
      value: current.name,
      oninput: (/** @type {Event} */ event) =>
        (current.name = /** @type {HTMLInputElement} */ (event.target).value),
      onkeydown: (/** @type {KeyboardEvent} */ event) => {
        if (event.key === 'Enter' && !busy) copy(e, current.name);
      },
    });
    const send = () => copy(e, current.name);
    const go = button('opt-env-copy-go', 'Copy', send, { kind: 'sm', disabled: busy });
    return h('div', { class: 'opt-env-ask' }, input, cancel, go);
  }

  /** @param {any} e  @param {number} i  @param {boolean} admin */
  function entry(e, i, admin) {
    const at = `${e.source}:${e.id}:${i}`;
    const label = e.display_name || e.name;
    const act = (/** @type {'copy'|'delete'} */ what) => () => ask({ at, ask: what, name: '' });
    const own = admin && e.source === 'stored';
    return h(
      'div',
      { class: 'opt-env-entry', 'data-environment': e.name },
      h(
        'div',
        { class: 'opt-env-line' },
        h(
          'span',
          { class: 'opt-pick-name' },
          h('span', { class: 'opt-pick-label', text: label }),
          h('span', {
            class: 'opt-pick-sub',
            text: [label === e.name ? '' : e.name, ORIGINS[e.source]].filter(Boolean).join(' · '),
          })
        ),
        own
          ? button(`opt-env-change-${i}`, 'Change', () => frame.form(e), {
              name: `Change ${label}`,
            })
          : null,
        admin && e.valid
          ? button(`opt-env-copy-${i}`, 'Copy', act('copy'), { name: `Copy ${label}` })
          : null,
        own
          ? button(`opt-env-delete-${i}`, 'Delete', act('delete'), { name: `Delete ${label}` })
          : null
      ),
      e.valid ? null : issueLine(`Cannot be used: ${e.error || 'no reason given'}`),
      asked?.at === at ? question(e) : null,
      ...(asked?.at === at ? refused.map(issueLine) : [])
    );
  }

  function draw() {
    if (!alive || !latest) return;
    const { environments, rights } = latest;
    const { list, error } = environments;
    const admin = rights.admin === true;
    const who = whoCanChange(rights);
    const reread = button('opt-env-reread', 'Read again', () => void actions.loadCatalog());
    if (!list && !error) {
      renderState(body, { loading: true, message: 'Reading the environments' });
    } else {
      redraw(
        body,
        noteNode(note),
        error
          ? banner('err', 'unread', `The environments could not be read: ${error} `, reread)
          : null,
        who ? h('p', { class: 'opt-note', text: who }) : null,
        list && !list.length
          ? h('p', { class: 'osprey-list-empty opt-flush', text: 'No environment exists yet.' })
          : null,
        ...(list || []).map((e, i) => entry(e, i, admin))
      );
    }
    redraw(
      foot,
      button('opt-env-close', 'Close', frame.close),
      admin
        ? button('opt-env-new', 'New environment', () => frame.form(null), { kind: 'primary' })
        : null
    );
  }

  return {
    update(state) {
      latest = state;
      const { environments, rights } = state;
      const key = JSON.stringify([environments, rights]);
      if (key === drawn) return;
      drawn = key;
      draw();
    },
    leave: () => true,
    end: () => (alive = false),
  };
}
