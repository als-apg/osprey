// @ts-check
/**
 * OSPREY Channel Finder — the panel's route grammar.
 *
 * One statement of what a panel hash looks like (Deep links, Panel view
 * contract): `#/channel/<name>`, `#/server/<name>`, `#/channels?q=<words>&server=<name>`,
 * `#/servers` (the server fleet),
 * `#/machine-state?a=<side>&b=<side>&system=<name>&show=<group>` (a comparison)
 * and `#/<view>`, where `<name>` is one percent-encoded segment.
 * {@link parseRoute} reads a hash and {@link formatRoute} writes one; they are
 * inverses. Values are encoded with encodeURIComponent and never through
 * URLSearchParams, so a `+` is a plus. No imports and no side effects, so any
 * view module may import it.
 */

/** The repeatable All PVs filters a route carries beside `q`, in hash order. */
export const FACET_KEYS = /** @type {const} */ ([
  'origin',
  'server',
  'record_type',
  'alarm',
  'archived',
]);

/**
 * The family a view belongs to: the pv and ioc routes are pages of All PVs;
 * any other view is its own.
 * @param {string} view
 * @returns {string}
 */
export function familyOf(view) {
  return view === 'channel' || view === 'server' ? 'channels' : view;
}

/** @typedef {typeof FACET_KEYS[number]} FacetKey */

/**
 * Route parameters: `name` for pv and ioc; for channels, the view's words `q`
 * and the filters, one list per {@link FACET_KEYS} key; for machine-state, the
 * two sides `a` and `b`, the chosen systems and the open group `show`. A side
 * and a group are the text of the link, not checked here.
 * @typedef {{
 *   name?: string,
 *   q?: string,
 *   a?: string,
 *   b?: string,
 *   system?: string[],
 *   show?: string,
 * } & Partial<Record<FacetKey, string[]>>} RouteParams
 */

/** @typedef {{ view: string, params: RouteParams }} Route */

/**
 * The query params a view carries, in hash order.
 * @type {Record<string, readonly (keyof RouteParams)[]>}
 */
const QUERY_KEYS = {
  channels: ['q', ...FACET_KEYS],
  'machine-state': ['a', 'b', 'system', 'show'],
};

/** The query params that repeat, each a list. @type {ReadonlySet<string>} */
const LIST_KEYS = new Set([...FACET_KEYS, 'system']);

/** @param {string} view @returns {readonly (keyof RouteParams)[]} */
const queryKeys = (view) => (Object.hasOwn(QUERY_KEYS, view) ? QUERY_KEYS[view] : []);

/**
 * The params of a view's query: a list for each of {@link LIST_KEYS}, the first
 * value of any other key, and nothing for a key the view does not carry or an
 * empty value. Only `q` counts when it is empty: it clears the shared words.
 * Values are decoded as a `<name>` is and not by URLSearchParams, because a `+`
 * in them is a plus; a malformed one throws.
 * @param {string} view
 * @param {string} query
 * @returns {RouteParams}
 */
function queryParams(view, query) {
  /** @type {Record<string, any>} */
  const params = {};
  for (const part of query.split('&')) {
    const at = part.indexOf('=');
    const key = queryKeys(view).find((known) => known === part.slice(0, at));
    const value = part.slice(at + 1);
    if (at < 0 || !key || (!value && key !== 'q')) continue;
    if (LIST_KEYS.has(key)) (params[key] ??= []).push(decodeURIComponent(value));
    else params[key] ??= decodeURIComponent(value);
  }
  return params;
}

/**
 * Parse a location hash: a bare view name (`#explore`), or a route of the Deep
 * links form (`#/channel/<name>`, `#/server/<name>`, `#/channels?q=<words>&server=<name>`).
 * Whether the view exists is not judged here: only a malformed route answers
 * null.
 * @param {string} hash
 * @returns {Route|null}
 */
export function parseRoute(hash) {
  const route = hash.replace(/^#\/?/, '');
  const queryAt = route.indexOf('?');
  const path = queryAt < 0 ? route : route.slice(0, queryAt);
  const query = queryAt < 0 ? '' : route.slice(queryAt + 1);
  const [view, ...rest] = path.split('/');
  try {
    if (view === 'channel' || view === 'server') {
      if (rest.length !== 1 || !rest[0]) return null;
      return { view, params: { name: decodeURIComponent(rest[0]) } };
    }
    if (rest.length) return null;
    return { view: view || 'explore', params: queryParams(view, query) };
  } catch {
    return null; // malformed percent-encoding
  }
}

/**
 * The hash of a route, the inverse of {@link parseRoute}. On channels `q` is
 * written whenever it is set, empty included: `#/channels?q=` clears the shared
 * words where `#/channels` keeps them.
 * @param {Route} route
 * @returns {string}
 * @throws {TypeError} a pv or ioc route without a name
 */
export function formatRoute({ view, params }) {
  if (view === 'channel' || view === 'server') {
    if (params.name === undefined) throw new TypeError(`a ${view} route needs a name`);
    return `#/${view}/${encodeURIComponent(params.name)}`;
  }
  const parts = queryKeys(view).flatMap((key) =>
    [params[key] ?? []].flat().map((value) => `${key}=${encodeURIComponent(value)}`)
  );
  return parts.length ? `#/${view}?${parts.join('&')}` : `#/${view}`;
}

/**
 * The All PVs route for `words`: the trimmed words as `q`, none when blank.
 * @param {string} words
 * @returns {string}
 */
export function channelsHash(words) {
  const text = words.trim();
  return formatRoute({ view: 'channels', params: text ? { q: text } : {} });
}
