// @ts-check
/* OSPREY Web Terminal — Settings page: search and first-screen words
 *
 * Pure helpers, no DOM: the value phrase of each first-screen row, the search
 * answers over the served search index (grouped under Channels, Permissions,
 * Helpers and Skills, in that order), and the command palette's Settings
 * group fed by the same index. A query matches when every token (split on
 * whitespace and ':') appears in the entry's words, case-insensitive.
 */

/**
 * One first-screen row as GET /api/settings serves it.
 * @typedef {{
 *   id: string,
 *   label: string,
 *   count?: number | null,
 *   value?: string | null,
 *   limits?: boolean,
 *   code_review?: boolean,
 *   watchdog?: boolean,
 *   instructions?: number,
 *   helpers?: number,
 *   skills?: number,
 *   help?: string | null,
 *   counts?: Record<string, number> | null,
 *   loosens?: number | null,
 *   accepted?: number | null,
 *   switches?: Array<{ name: string, label?: string, on: boolean }>,
 *   copy?: Record<string, any>,
 * }} OverviewRow
 */

/**
 * The served search index.
 * @typedef {{
 *   channels: Array<{ name: string, refused: string | null, section: string }>,
 *   permissions: Array<{ label: string, value: string, group: string, section: string }>,
 *   helpers: Array<{ name: string, description: string, section: string }>,
 *   skills: Array<{ name: string, description: string, section: string }>,
 * }} SearchIndex
 */

/**
 * One search answer: a title (a channel name, an action, a helper or skill
 * name), one secondary line, and the section whose detail it opens.
 * @typedef {{
 *   kind: 'channel' | 'permission' | 'helper' | 'skill',
 *   title: string,
 *   detail: string | null,
 *   warn: boolean,
 *   section: string,
 *   name: string,
 * }} Answer
 */

/**
 * A group of answers; `more` counts the matches past the cap.
 * @typedef {{ group: string, section: string, answers: Answer[], more: number }} AnswerGroup
 */

/** Answers shown per group before the rest are counted. */
export const ANSWER_CAP = 4;

/** Palette rows offered by the Settings group for one query. */
const PALETTE_CAP = 8;

/**
 * @param {string} q
 * @returns {string[]}
 */
export function queryTokens(q) {
  return String(q ?? '')
    .toLowerCase()
    .split(/[\s:]+/)
    .filter(Boolean);
}

/**
 * @param {string} words
 * @param {string[]} tokens
 */
function matches(words, tokens) {
  const hay = words.toLowerCase();
  return tokens.every((t) => hay.includes(t));
}

/** @param {number} n @param {string} one @param {string} many */
function plural(n, one, many) {
  return `${n} ${n === 1 ? one : many}`;
}

/** @template T @param {T[] | undefined} list @returns {T[]} */
function listOf(list) {
  return Array.isArray(list) ? list : [];
}

/**
 * The answers for `q`, grouped; groups without a match are dropped.
 * @param {SearchIndex | null | undefined} index
 * @param {string} q
 * @returns {AnswerGroup[]}
 */
export function searchAnswers(index, q) {
  const tokens = queryTokens(q);
  if (!tokens.length || !index) return [];
  /** @type {Array<{ group: string, section: string, all: Answer[] }>} */
  const groups = [
    {
      group: 'Channels',
      section: 'channel-limits',
      all: listOf(index.channels)
        .filter((c) => matches(c.name, tokens))
        .map((c) => ({
          kind: /** @type {const} */ ('channel'),
          title: c.name,
          detail: c.refused ? 'Writes refused.' : null,
          warn: Boolean(c.refused),
          section: c.section,
          name: c.name,
        })),
    },
    {
      group: 'Permissions',
      section: 'permissions',
      all: listOf(index.permissions)
        .filter((p) => matches(`${p.group} ${p.label}`, tokens))
        .map((p) => ({
          kind: /** @type {const} */ ('permission'),
          title: p.label,
          detail: p.value,
          warn: false,
          section: p.section,
          name: p.label,
        })),
    },
    {
      group: 'Helpers',
      section: 'assistant',
      all: listOf(index.helpers)
        .filter((h) => matches(`${h.name} ${h.description} helper`, tokens))
        .map((h) => ({
          kind: /** @type {const} */ ('helper'),
          title: h.name,
          detail: h.description || null,
          warn: false,
          section: h.section,
          name: h.name,
        })),
    },
    {
      group: 'Skills',
      section: 'assistant',
      all: listOf(index.skills)
        .filter((s) => matches(`${s.name} ${s.description} skill`, tokens))
        .map((s) => ({
          kind: /** @type {const} */ ('skill'),
          title: s.name,
          detail: s.description || null,
          warn: false,
          section: s.section,
          name: s.name,
        })),
    },
  ];
  return groups
    .filter((g) => g.all.length)
    .map((g) => ({
      group: g.group,
      section: g.section,
      answers: g.all.slice(0, ANSWER_CAP),
      more: Math.max(0, g.all.length - ANSWER_CAP),
    }));
}

/**
 * A requests row's value: each non-zero count with its served word, joined in
 * the order given; the served empty sentence when every count is zero, and
 * nothing when the count is unknown (the store could not be read).
 * @param {OverviewRow} row
 * @param {Array<[string, number | null | undefined]>} counts
 */
function joinCounts(row, counts) {
  if (row.count == null) return '';
  const words = row.copy ?? {};
  const parts = counts.filter(([, n]) => n).map(([state, n]) => `${n} ${words[state] ?? state}`);
  return parts.length ? parts.join(', ') : (row.value ?? '');
}

/**
 * The one value a first-screen row shows. `warn` marks a value that reads
 * something off.
 * @param {OverviewRow} row
 * @returns {{ text: string, warn: boolean }}
 */
export function rowValue(row) {
  switch (row.id) {
    case 'channel-limits':
      if (row.count)
        return {
          text: `${plural(row.count, 'channel has', 'channels have')} a limit`,
          warn: false,
        };
      return { text: row.value ?? '', warn: false };
    case 'permissions':
      if (row.value) return { text: row.value, warn: true };
      if (row.count == null) return { text: '', warn: false };
      return { text: `${plural(row.count, 'action asks', 'actions ask')} you first`, warn: false };
    case 'checks':
      return {
        text: `limits ${row.limits ? 'on' : 'off'}, code review ${row.code_review ? 'on' : 'off'}`,
        warn: false,
      };
    case 'notes':
      if (row.count) return { text: plural(row.count, 'note', 'notes'), warn: false };
      return { text: row.value ?? '', warn: false };
    case 'assistant':
      return { text: 'instructions, helpers, skills', warn: false };
    case 'requests':
      return { text: joinCounts(row, Object.entries(row.counts ?? {})), warn: false };
    case 'incoming':
      return {
        text: joinCounts(row, [
          ['waiting', row.count],
          ['loosens', row.loosens],
          ['accepted', row.accepted],
        ]),
        warn: false,
      };
    case 'live-switches': {
      // Each of the admin's own switches, on or off in the served words; amber while any is off.
      const switches = Array.isArray(row.switches) ? row.switches : [];
      const words = row.copy ?? {};
      return {
        text: switches
          .map(
            (sw) => `${String(sw.label ?? sw.name).toLowerCase()} ${sw.on ? words.on : words.off}`
          )
          .join(', '),
        warn: switches.some((sw) => !sw.on),
      };
    }
    default:
      return { text: '', warn: false };
  }
}

/**
 * The command palette's Settings group: the search answers as palette rows,
 * read from the index `load` returns once per palette open.
 * @param {{
 *   load: () => Promise<SearchIndex>,
 *   reveal: (answer: Answer) => void,
 * }} deps
 * @returns {import('../palette-registry.js').AsyncProvider}
 */
export function createSettingsProvider(deps) {
  /** @type {SearchIndex | null} */
  let index = null;
  let state = /** @type {'idle' | 'loading' | 'ok' | 'error'} */ ('idle');
  return {
    group: 'Settings',
    start(onChange) {
      if (state !== 'idle') return;
      state = 'loading';
      deps.load().then(
        (value) => {
          index = value;
          state = 'ok';
          onChange();
        },
        () => {
          state = 'error';
          onChange();
        }
      );
    },
    search(q) {
      if (state === 'loading' || state === 'idle') return null;
      if (state === 'error') return [];
      return searchAnswers(index, q)
        .flatMap((g) => g.answers)
        .slice(0, PALETTE_CAP)
        .map((answer) => ({
          label: answer.title,
          ...(answer.detail ? { detail: answer.detail } : {}),
          run: () => deps.reveal(answer),
        }));
    },
  };
}
