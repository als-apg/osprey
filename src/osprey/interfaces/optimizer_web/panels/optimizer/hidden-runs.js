// @ts-check
/**
 * The stored runs that this account removed from its history of runs, as a
 * slice of the store (`state.hidden`).
 *
 * The optimizer service deletes no stored run. "Remove from history" puts the
 * run on a list that the sidecar keeps for each account (`relay/hidden-runs`):
 * the run stays on the service, where the agent's tools still read it, and
 * the panel leaves it out of the runs list, the table of stored runs and the
 * runs to compare with. "Show" lists the removed runs again, dimmed and
 * marked; "Put back" takes a run off the list.
 *
 * A read of the list that fails keeps the last list. A read sent before a
 * change answered, or while one is under way, is dropped: it cannot bring
 * back a list that the change replaced. The answer to a change is the list
 * after it. "Show" starts off and is not kept.
 *
 * @module hidden-runs
 */

/**
 * `ids`: the run ids on the list. `show`: the removed runs are listed again.
 * `pending`: a change is under way. `note`: why the last action on stored
 * runs failed (a refused change, a run that could not be read or copied),
 * shown where the runs are listed until the next change or a dismissal.
 * `version`: counts the changes answered, so a read sent before one is
 * dropped.
 *
 * @typedef {{
 *   ids: string[],
 *   show: boolean,
 *   pending: boolean,
 *   note: string|null,
 *   version: number,
 * }} Hidden
 *
 * @typedef {{ type: 'hidden/read', ids: string[], version: number }
 *   | { type: 'hidden/sent' }
 *   | { type: 'hidden/answered', ids: string[]|null, error: string|null }
 *   | { type: 'hidden/show', show: boolean }
 *   | { type: 'hidden/note', text: string|null }} HiddenEvent
 */

/** @returns {Hidden} */
export function hiddenInit() {
  return { ids: [], show: false, pending: false, note: null, version: 0 };
}

/**
 * The run ids of an answer of `relay/hidden-runs` (`{ "hidden": [...] }`);
 * null for any other shape.
 *
 * @param {unknown} data
 * @returns {string[]|null}
 */
export function hiddenIds(data) {
  const list = data && typeof data === 'object' ? /** @type {any} */ (data).hidden : null;
  if (!Array.isArray(list) || !list.every((id) => typeof id === 'string')) return null;
  return list;
}

/**
 * @param {string[]} a
 * @param {string[]} b
 */
const sameIds = (a, b) => a.length === b.length && a.every((id, i) => id === b[i]);

/**
 * The list after `ids` came: with nothing left to show, Show turns off, so the
 * next run removed leaves the list at once.
 *
 * @param {Hidden} hidden
 * @param {string[]} ids
 * @returns {Hidden}
 */
function withIds(hidden, ids) {
  return { ...hidden, ids, show: ids.length ? hidden.show : false };
}

/**
 * @param {import('./store.js').State} state
 * @param {HiddenEvent} event
 * @returns {import('./store.js').State}
 */
export function reduceHidden(state, event) {
  const hidden = state.hidden;
  switch (event.type) {
    case 'hidden/read':
      if (hidden.pending || event.version !== hidden.version) return state;
      if (sameIds(hidden.ids, event.ids)) return state;
      return { ...state, hidden: withIds(hidden, event.ids) };
    case 'hidden/sent':
      return { ...state, hidden: { ...hidden, pending: true, note: null } };
    case 'hidden/answered': {
      const next = { ...hidden, pending: false, note: event.error };
      if (!event.ids) return { ...state, hidden: next };
      return { ...state, hidden: { ...withIds(next, event.ids), version: hidden.version + 1 } };
    }
    case 'hidden/show':
      return { ...state, hidden: { ...hidden, show: event.show } };
    case 'hidden/note':
      return { ...state, hidden: { ...hidden, note: event.text } };
    default:
      return state;
  }
}
