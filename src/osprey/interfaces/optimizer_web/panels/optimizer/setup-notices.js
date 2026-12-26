// @ts-check
/**
 * The set-up's notices and small parts: what holds Save and why (a refused
 * save, a stored draft that could not be read, a draft that changed on the
 * service while it was open, an environment that changed meanwhile), knobs a
 * stored draft names that its environment no longer has, a list a picker offers that could not be read, the folders
 * of the inspector, the stage's empty state.
 *
 * @module setup-notices
 */

import { icon } from '/design-system/js/icons.js';
import { targetLabel } from './config-sections.js';
import { formFromEnv } from './draft-model.js';
import { whoCanChange } from './environment-model.js';
import { banner, button, issueLine } from './form-parts.js';
import { h } from './hyperscript.js';
import { againButton } from './knob-limits.js';
import { draftMoved, seedSource } from './setup-model.js';

/**
 * @typedef {import('./approval-model.js').EnvironmentDetails} EnvironmentDetails
 * @typedef {import('./draft-model.js').FormState} FormState
 */

/**
 * The notices at the top of the set-up's inspector.
 *
 * @param {import('./store.js').State} state  a state with a set-up open
 * @param {{
 *   hasForm: boolean,
 *   unreadable: boolean,
 *   moved: boolean,
 *   message: string|null,
 *   onSaveNew: () => void,
 *   onLoadNew: () => void,
 *   onKeepMine: () => void,
 *   onReadEnvironment: () => void,
 * }} parts  `unreadable`: the stored draft could not be read; `moved`: it
 *   changed on the service since the form was seeded; `onReadEnvironment`
 *   reads the environment of the set-up again
 * @returns {(HTMLElement|null)[]}
 */
export function setupNotices(state, parts) {
  const setup = /** @type {import('./store.js').Setup} */ (state.setup);
  const entry = state.envs[setup.environment];
  return [
    setup.jobId
      ? h(
          'p',
          { class: 'opt-note' },
          'This edits the stored draft. ',
          button('opt-su-save-new', 'Save as a new draft', parts.onSaveNew, {
            disabled: !parts.hasForm || setup.saving,
          })
        )
      : null,
    // Every reason, read out once; each also shows at the field it names.
    setup.issues.length
      ? banner('err', 'refused', h('b', { text: 'Not saved. ' }), setup.issues.join(' '))
      : null,
    parts.unreadable
      ? banner(
          'err',
          'unreadable',
          h('b', { text: 'The stored draft could not be read. ' }),
          'Saving is held, so nothing replaces it. Discard, then open the draft again.'
        )
      : null,
    parts.moved
      ? banner(
          'warn',
          'draft-changed',
          h('b', { text: 'The stored draft changed on the service. ' }),
          'Saving is held. Load the new version (the edits here are dropped), or keep your ' +
            'edits (a save then replaces the new version). ',
          button('opt-su-load-new', 'Load the new version', parts.onLoadNew),
          button('opt-su-keep-mine', 'Keep my edits', parts.onKeepMine)
        )
      : null,
    parts.message ? banner('warn', 'message', parts.message) : null,
    entry?.error
      ? banner(
          'err',
          'environment',
          `${entry.error} `,
          button('opt-su-env-details-reread', 'Read again', parts.onReadEnvironment)
        )
      : null,
  ];
}

/**
 * The knobs a stored draft tunes that its environment no longer has, or null.
 *
 * @param {string[]} gone
 * @returns {HTMLElement|null}
 */
export function missingKnobsNotice(gone) {
  if (!gone.length) return null;
  const one = gone.length === 1;
  return banner(
    'warn',
    'missing-knobs',
    `The stored draft tunes ${one ? 'a knob' : 'knobs'} this environment no longer has: ` +
      `${gone.join(', ')}. A save leaves ${one ? 'it' : 'them'} out.`
  );
}

/**
 * What tells one content of an environment from another.
 *
 * @param {EnvironmentDetails|null|undefined} env
 */
export const contentOf = (env) => JSON.stringify([env?.id ?? null, env?.revision ?? null]);

/**
 * The environment changed while the set-up on it was open: its windows are
 * from before.
 *
 * @param {{ onAgain: () => void, onKeep: () => void }} hooks
 * @returns {HTMLElement}
 */
export function environmentNotice({ onAgain, onKeep }) {
  return banner(
    'warn',
    'environment-changed',
    h('b', { text: 'The environment changed. ' }),
    'The windows here are from before. Set up again from it (the edits here are dropped), or ' +
      'keep your edits and check them against the ranges it has now. ',
    button('opt-su-env-again', 'Set up again', onAgain),
    button('opt-su-env-keep', 'Keep my edits', onKeep)
  );
}

/**
 * The knobs of a form after its environment changed: those the environment
 * has now, as they were typed; a knob new to it is not in the run.
 *
 * @param {FormState} form
 * @param {EnvironmentDetails} env
 * @returns {FormState['vars']}
 */
export function keptKnobs(form, env) {
  const typed = new Map(form.vars.map((v) => [v.name, v]));
  return formFromEnv(env, {}).vars.map((v) => typed.get(v.name) ?? { ...v, include: false });
}

/**
 * The line over the knobs on whose limits they show, with the control that
 * asks again.
 *
 * @param {string} target  '' while none is picked
 * @param {() => void} onAgain
 * @returns {HTMLElement}
 */
export function limitsLine(target, onAgain) {
  return target
    ? h(
        'div',
        { class: 'opt-lim-head' },
        h('span', { class: 'opt-text', text: `Limits as on ${targetLabel(target)}.` }),
        againButton(onAgain)
      )
    : h('p', { class: 'opt-note', text: 'Pick a control target to see the limits of each knob.' });
}

/**
 * The environments that cannot be used, each with its reason, and an
 * environment picked that is not in the list; null when there is nothing to say.
 *
 * @param {any[]} environments  `GET environments`
 * @param {string} picked
 */
export function unusableList(environments, picked) {
  const lines = environments
    .filter((e) => e.valid === false)
    .map((e) => `${e.display_name || e.name} cannot be used: ${e.error || 'no reason given'}`);
  if (picked && environments.length && !environments.some((e) => e.name === picked)) {
    lines.unshift(`${picked} is not in the list of environments. Pick another one.`);
  }
  return lines.length
    ? h('div', { class: 'opt-su-unusable', 'data-part': 'unusable' }, ...lines.map(issueLine))
    : null;
}

/**
 * The environments and the model files where they could not be read.
 *
 * @param {import('./store.js').State} state
 * @param {() => void} onRead
 */
export function unreadLists({ environments, models }, onRead) {
  return {
    environments: unreadList('opt-su-env-reread', 'The environments', environments.error, onRead),
    models: unreadList('opt-su-model-reread', 'The model files', models.error, onRead),
  };
}

/**
 * A folder of the inspector; its summary's aside is written by `writeReadouts`.
 *
 * @param {string} key
 * @param {string} title
 * @param {(Node|null)[]} content
 * @param {boolean} open
 * @param {(open: boolean) => void} onToggle
 * @returns {HTMLElement}
 */
export function setupFolder(key, title, content, open, onToggle) {
  const det = h(
    'details',
    { class: 'osprey-folder opt-folder', open, 'data-folder': key },
    h('summary', null, title, h('span', { class: 'osprey-aside', 'data-live': `aside-${key}` })),
    h('div', { class: 'opt-folder-body' }, ...content)
  );
  det.addEventListener('toggle', () => onToggle(/** @type {HTMLDetailsElement} */ (det).open));
  return det;
}

/**
 * The button that reads the values now again.
 *
 * @param {() => void} onclick
 * @returns {HTMLElement}
 */
export function rereadButton(onclick) {
  return h(
    'button',
    {
      type: 'button',
      class: 'osprey-btn ghost sm opt-reread',
      title: 'Read the values now again',
      onclick,
    },
    icon('refresh', { size: 14 }),
    'Read again'
  );
}

/**
 * A list a picker offers (the environments, the model files) that could not
 * be read: why, and the control that reads it again. Null when it was read.
 *
 * @param {string} id  the id of the control
 * @param {string} what  the list, as the start of a sentence
 * @param {string|null} error
 * @param {() => void} onRead
 * @returns {HTMLElement|null}
 */
export function unreadList(id, what, error, onRead) {
  if (!error) return null;
  return h(
    'div',
    { class: 'osprey-field', 'data-unread': id },
    issueLine(`${what} could not be read: ${error}`),
    h(
      'button',
      { type: 'button', class: 'osprey-btn ghost sm', id, onclick: () => onRead() },
      icon('refresh', { size: 14 }),
      'Read again'
    )
  );
}

/**
 * Why Save is held besides a missing form or a save in flight, or null.
 *
 * @param {import('./store.js').State} state
 * @param {string|null} accepted  the revision the form was seeded from or confirmed against
 */
export function heldWhy(state, accepted) {
  if (state.setup?.jobId && !seedSource(state).config) return 'The stored draft could not be read.';
  return draftMoved(state, accepted) ? 'The stored draft changed on the service.' : null;
}

/**
 * How far a save has come, and why Save is held while it is.
 *
 * @param {import('./store.js').Setup} setup
 * @param {string|null} held  why Save is held besides a missing form or a save in flight
 * @returns {{ status: string, why: string }}
 */
export function saveWords({ issues, saving, environment }, held) {
  const n = issues.length;
  const problems = n ? `${n} problem${n === 1 ? '' : 's'}` : 'Not saved';
  const waiting = environment ? 'The environment is loading.' : 'Pick an environment first.';
  return {
    status: saving ? 'Saving…' : problems,
    why: held || (saving ? 'Saving…' : waiting),
  };
}

/**
 * The reasons at each knob, as the flags the stage draws.
 *
 * @param {Record<string, string[]>} byKnob
 * @returns {Record<string, import('./config-sections.js').Flag>}
 */
export function knobFlags(byKnob) {
  return Object.fromEntries(
    Object.entries(byKnob).map(([name, list]) => [name, { tone: 'err', text: list.join(' ') }])
  );
}

/**
 * What the stage says while no environment exists: who can make one, and for
 * an admin the way to do it. Null when one is picked, when there are some, and
 * when the list was not read.
 *
 * @param {import('./store.js').State} state
 * @param {() => void} onNew
 */
export function noEnvironment({ setup, environments, rights }, onNew) {
  if (setup?.environment || environments.error || environments.list?.length !== 0) return null;
  const who = whoCanChange(rights);
  return {
    message: 'No environment exists yet',
    detail: `A run needs one: it names the knobs a run may set and the measurements it reads.${who ? ` ${who}` : ''}`,
    ...(rights.admin === true ? { action: { label: 'New environment', onClick: onNew } } : {}),
  };
}

/**
 * What the stage says while it has no form to draw. An environment that
 * could not be read offers to read it again.
 *
 * @param {import('./store.js').Setup} setup
 * @param {import('./store.js').EnvEntry|undefined} entry
 * @param {string|null} why  why Save is held, if it is
 * @param {() => void} onReadEnvironment
 * @returns {{ message: string, loading?: boolean, detail?: string, action?: { label: string, onClick: () => void } }}
 */
export function emptyStage(setup, entry, why, onReadEnvironment) {
  if (!setup.environment) {
    return {
      message: 'Pick an environment',
      detail: 'Pick an environment and a control target in the inspector to set up a run.',
    };
  }
  if (entry?.error) {
    return {
      message: 'The environment could not be read',
      detail: entry.error,
      action: { label: 'Read again', onClick: () => onReadEnvironment() },
    };
  }
  if (why) return { message: why };
  return { loading: true, message: 'Reading the environment' };
}
