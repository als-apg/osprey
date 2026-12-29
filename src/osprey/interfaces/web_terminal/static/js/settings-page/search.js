// @ts-check
/* OSPREY Web Terminal — Settings page: search and first-screen words
 *
 * The value phrase of each first-screen row, the search
 * answers over the served search index (grouped under Channels, Permissions,
 * Helpers, Skills and the headings in the texts, in that order), and the
 * command palette's Settings group fed by the same index. A query matches
 * when every token (split on whitespace and ':') appears in the entry's
 * words, case-insensitive. Each answer carries the target that opens its row;
 * the group names and the refused word are the served ones. The search field
 * above the tree draws those answers, the channels the limits table does not
 * list read for its text among them.
 */

import { fetchJSON } from '../api.js';
import { el } from '/design-system/js/dom.js';

/**
 * One first-screen row as GET /api/settings serves it.
 * @typedef {{
 *   id: string,
 *   label: string,
 *   count?: number | null,
 *   value?: string | null,
 *   limits?: boolean,
 *   code_review?: boolean,
 *   instructions?: number,
 *   helpers?: number,
 *   skills?: number,
 *   help?: string | null,
 *   counts?: Record<string, number> | null,
 *   loosens?: number | null,
 *   accepted?: number | null,
 *   copy?: Record<string, any>,
 * }} OverviewRow
 */

/**
 * The served search index. `copy.groups` names the answer groups; a heading
 * names the text it is first in, that text's kind and the part it stands in.
 * @typedef {{
 *   channels: Array<{ name: string, refused: string | null, section: string, change?: object }>,
 *   permissions: Array<{ label: string, value: string, group: string, section: string }>,
 *   helpers: Array<{ name: string, description: string, section: string }>,
 *   skills: Array<{ name: string, description: string, section: string }>,
 *   headings?: Array<{ name: string, text: string, kind: string, part: string, section: string }>,
 *   copy?: {
 *     groups?: Partial<Record<'channels' | 'permissions' | 'helpers' | 'skills' | 'headings', string>>,
 *     writes_refused?: string,
 *     [word: string]: any,
 *   },
 * }} SearchIndex
 */

/**
 * One channel the limits table does not list, as the not-listed lookup
 * serves it; `unknown` is the flag word of a name the channel database does
 * not have either.
 * @typedef {{
 *   name: string,
 *   unit?: string | null,
 *   unit_unknown?: string | null,
 *   description?: string | null,
 *   unknown?: string | null,
 *   change?: object,
 * }} UnlistedChannel
 */

/**
 * One answer of the not-listed lookup for the field's text: its rows, and
 * the text itself as an unknown channel when it is one.
 * @typedef {{ rows?: UnlistedChannel[], unknown?: UnlistedChannel | null }} NotListed
 */

/**
 * One search answer: a title (a channel name, an action, a helper or skill
 * name, a heading), one secondary line, the section whose detail it opens and
 * the target naming its row there. A channel answer carries the limit line's
 * change object when the login can stage one.
 * @typedef {{
 *   kind: 'channel' | 'permission' | 'helper' | 'skill' | 'heading',
 *   title: string,
 *   detail: string | null,
 *   warn: boolean,
 *   section: string,
 *   name: string,
 *   target: import('./page.js').SettingsTarget,
 *   change?: object,
 * }} Answer
 */

/**
 * A group of answers; `more` counts the matches past the cap.
 * @typedef {{ group: string, section: string, answers: Answer[], more: number }} AnswerGroup
 */

/** Answers shown per group before the rest are counted. */
export const ANSWER_CAP = 4;

/** Headings shown before the rest are counted. */
export const HEADING_CAP = 8;

/** Palette rows offered by the Settings group for one query. */
const PALETTE_CAP = 8;

/** The group names used where the index serves none. */
const GROUPS = {
  channels: 'Channels',
  permissions: 'Permissions',
  helpers: 'Helpers',
  skills: 'Skills',
  headings: 'Headings in the texts',
};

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
 * A channel answer; `change` rides along when served.
 * @param {string} name
 * @param {string | null} detail
 * @param {boolean} warn
 * @param {object | undefined} change
 * @returns {Answer}
 */
function channelAnswer(name, detail, warn, change) {
  return {
    kind: 'channel',
    title: name,
    detail,
    warn,
    section: 'channel-limits',
    name,
    target: { section: 'channel-limits', name },
    ...(change ? { change } : {}),
  };
}

/**
 * The Channels answers: the index's matches, then the not-listed lookup's
 * rows for the same text; the unknown-name row comes last and is never
 * counted away behind the cap.
 * @param {SearchIndex} index
 * @param {string[]} tokens
 * @param {NotListed | null | undefined} notListed
 * @param {string} refused  the served word of a refused channel
 * @returns {{ all: Answer[], always: Answer[] }}
 */
function channelAnswers(index, tokens, notListed, refused) {
  const all = listOf(index.channels)
    .filter((c) => matches(c.name, tokens))
    .map((c) => channelAnswer(c.name, c.refused ? refused : null, Boolean(c.refused), c.change));
  const seen = new Set(all.map((a) => a.name));
  for (const row of listOf(notListed?.rows)) {
    if (!row?.name || seen.has(row.name)) continue;
    seen.add(row.name);
    all.push(
      channelAnswer(
        row.name,
        row.unknown ?? row.description ?? null,
        Boolean(row.unknown),
        row.change
      )
    );
  }
  const unknown = notListed?.unknown;
  const always =
    unknown?.name && !seen.has(unknown.name)
      ? [channelAnswer(unknown.name, unknown.unknown ?? null, true, unknown.change)]
      : [];
  return { all, always };
}

/**
 * The answers for `q`, grouped; groups without a match are dropped. The
 * Channels group takes in `notListed`, the not-listed lookup's answer for
 * the same text, when given.
 * @param {SearchIndex | null | undefined} index
 * @param {string} q
 * @param {NotListed | null} [notListed]
 * @returns {AnswerGroup[]}
 */
export function searchAnswers(index, q, notListed = null) {
  const tokens = queryTokens(q);
  if (!tokens.length || !index) return [];
  const names = { ...GROUPS, ...(index.copy?.groups ?? {}) };
  const channels = channelAnswers(
    index,
    tokens,
    notListed,
    String(index.copy?.writes_refused ?? 'Writes refused.')
  );
  /** @type {Array<{ group: string, section: string, all: Answer[], cap?: number, always?: Answer[] }>} */
  const groups = [
    {
      group: names.channels,
      section: 'channel-limits',
      all: channels.all,
      always: channels.always,
    },
    {
      group: names.permissions,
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
          target: { section: p.section, name: p.label },
        })),
    },
    .../** @type {const} */ (['helper', 'skill']).map((kind) => ({
      group: names[`${kind}s`],
      section: 'assistant',
      all: listOf(index[`${kind}s`])
        .filter((h) => matches(`${h.name} ${h.description} ${kind}`, tokens))
        .map((h) => ({
          kind,
          title: h.name,
          detail: h.description || null,
          warn: false,
          section: h.section,
          name: h.name,
          target: { section: h.section, kind, name: h.name },
        })),
    })),
    {
      group: names.headings,
      section: 'assistant',
      cap: HEADING_CAP,
      all: listOf(index.headings)
        .filter((h) => matches(h.name, tokens))
        .map((h) => ({
          kind: /** @type {const} */ ('heading'),
          title: h.name,
          detail: h.text || null,
          warn: false,
          section: h.section,
          name: h.text,
          target: {
            section: h.section,
            kind: h.kind,
            ...(h.kind === 'instructions' ? {} : { name: h.text }),
            part: h.part,
            heading: h.name,
          },
        })),
    },
  ];
  return groups
    .filter((g) => g.all.length || g.always?.length)
    .map((g) => {
      const cap = g.cap ?? ANSWER_CAP;
      return {
        group: g.group,
        section: g.section,
        answers: [...g.all.slice(0, cap), ...(g.always ?? [])],
        more: Math.max(0, g.all.length - cap),
      };
    });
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

/** A span of a heading set in backticks: inline code. */
const INLINE_CODE = /`([^`]+)`/g;

/**
 * A heading as words to read: its inline code drawn as code, never with the
 * backticks the Markdown source sets it in.
 * @param {string} label
 * @returns {Array<string | HTMLElement>}
 */
export function labelNodes(label) {
  /** @type {Array<string | HTMLElement>} */
  const found = [];
  let at = 0;
  for (const match of label.matchAll(INLINE_CODE)) {
    if (match.index > at) found.push(label.slice(at, match.index));
    const code = el('code', 'ic');
    code.textContent = match[1];
    found.push(code);
    at = match.index + match[0].length;
  }
  if (at < label.length) found.push(label.slice(at));
  return found;
}

/**
 * A heading as plain words, for a tooltip or a name read aloud: its inline
 * code without the backticks.
 * @param {string} label
 * @returns {string}
 */
export function plainLabel(label) {
  return label.replace(INLINE_CODE, '$1');
}

/**
 * The one value a first-screen row shows, composed from the row's served
 * words (`row.copy`). `warn` marks a value that reads something off.
 * @param {OverviewRow} row
 * @returns {{ text: string, warn: boolean }}
 */
export function rowValue(row) {
  const words = row.copy ?? {};
  switch (row.id) {
    case 'channel-limits':
    case 'notes':
      if (row.count) return { text: plural(row.count, words.one, words.many), warn: false };
      return { text: row.value ?? '', warn: false };
    case 'permissions':
      if (row.value) return { text: row.value, warn: true };
      if (row.count == null) return { text: '', warn: false };
      return { text: plural(row.count, words.one, words.many), warn: false };
    case 'checks':
      return {
        text: `${words.limits} ${row.limits ? words.on : words.off}, ${words.code_review} ${
          row.code_review ? words.on : words.off
        }`,
        warn: false,
      };
    case 'assistant':
      return { text: words.value ?? '', warn: false };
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

/**
 * The channels the limits table does not list that match `q`, the text
 * itself among them when it names an unknown channel.
 * @param {string} q
 * @param {AbortSignal} signal
 * @returns {Promise<NotListed>}
 */
function fetchNotListed(q, signal) {
  const params = new URLSearchParams({ q });
  return fetchJSON(`/api/settings/channel-limits/not-listed?${params}`, { signal });
}

/**
 * The search field above the tree and the answers that stand in for the
 * tree's rows while it holds text. The not-listed lookup is read for the
 * text where the overview has Channel limits; an answer for an older text is
 * dropped. Choosing an answer hands its target to `choose`.
 * @param {{
 *   overview: () => import('./page.js').SettingsOverview | null,
 *   lookup?: (q: string, signal: AbortSignal) => Promise<NotListed>,
 *   choose: (target: import('./page.js').SettingsTarget) => void,
 *   searching: (on: boolean) => void,
 * }} deps  `searching` hears when the answers start and stop standing in
 * @returns {{
 *   field: HTMLElement,
 *   answers: HTMLElement,
 *   dress: (frame: Record<string, any>) => void,
 *   clear: (notify?: boolean) => void,
 * }}
 */
export function createFinder(deps) {
  const lookup = deps.lookup ?? fetchNotListed;
  const field = el('div', 'settings-find');
  const label = el('label', 'osprey-search');
  const input = /** @type {HTMLInputElement} */ (el('input'));
  input.type = 'search';
  input.autocomplete = 'off';
  label.append(input);
  field.append(label);
  const answers = el('div', 'settings-find-answers');
  answers.hidden = true;
  input.addEventListener('input', () => setQuery(input.value));
  input.addEventListener('keydown', onKey);
  let query = '';
  /** @type {NotListed | null} */
  let notListed = null;
  /** @type {AbortController | null} */
  let lookingUp = null;

  /**
   * Write the served words into the field.
   * @param {Record<string, any>} frame  the panel's frame words
   */
  function dress(frame) {
    const copy = /** @type {Record<string, any>} */ (deps.overview()?.search?.copy ?? {});
    input.placeholder = String(copy.search_placeholder ?? '');
    const name = frame.find ?? copy.search_placeholder;
    if (name) input.setAttribute('aria-label', String(name));
  }

  /**
   * Take the field's text: answers for it while it holds any, the tree again
   * once it is empty.
   * @param {string} q
   * @param {boolean} [notify]
   */
  function setQuery(q, notify = true) {
    const was = query.trim() !== '';
    query = q;
    notListed = null;
    lookingUp?.abort();
    lookingUp = null;
    const searching = q.trim() !== '';
    answers.hidden = !searching;
    if (!searching) answers.replaceChildren();
    if (notify && searching !== was) deps.searching(searching);
    if (!searching) return;
    drawAnswers();
    if (!deps.overview()?.rows.some((row) => row.id === 'channel-limits')) return;
    const asked = new AbortController();
    lookingUp = asked;
    lookup(q.trim(), asked.signal).then(
      (served) => {
        if (lookingUp !== asked) return;
        lookingUp = null;
        notListed = served && typeof served === 'object' ? served : null;
        drawAnswers();
      },
      () => {
        if (lookingUp === asked) lookingUp = null;
      }
    );
  }

  /** Draw the answers for the field's text, grouped, or the served no-answer line. */
  function drawAnswers() {
    const overview = deps.overview();
    const index = /** @type {SearchIndex | undefined} */ (overview?.search);
    const words = /** @type {Record<string, any>} */ (index?.copy ?? {});
    const groups = searchAnswers(index, query, notListed);
    if (!groups.length) {
      answers.replaceChildren(textLine(String(words.nothing_matches ?? ''), 'fnone'));
      return;
    }
    /** @type {HTMLElement[]} */
    const out = [];
    for (const group of groups) {
      out.push(textLine(group.group, 'fhead'));
      for (const answer of group.answers) out.push(answerEl(answer));
      if (!group.more) continue;
      const section = overview?.rows.find((row) => row.id === group.section)?.label ?? group.group;
      const more = answerButton({ section: group.section }, 'fans more');
      more.append(textLine(`${group.more} ${words.more_in ?? ''} ${section}`, 'fd'));
      out.push(more);
    }
    answers.replaceChildren(...out);
  }

  /**
   * @param {string} text
   * @param {string} className
   */
  function textLine(text, className) {
    const line = el('div', className);
    line.textContent = text;
    return line;
  }

  /**
   * A button that opens `target` when chosen.
   * @param {import('./page.js').SettingsTarget} target
   * @param {string} className
   */
  function answerButton(target, className) {
    const button = /** @type {HTMLButtonElement} */ (el('button', className));
    button.type = 'button';
    button.addEventListener('click', () => deps.choose(target));
    return button;
  }

  /** @param {Answer} answer */
  function answerEl(answer) {
    const button = answerButton(answer.target, 'fans');
    button.dataset.kind = answer.kind;
    const title = el('span', answer.kind === 'channel' ? 'ft mono' : 'ft');
    if (answer.kind === 'channel') title.textContent = answer.title;
    else title.replaceChildren(...labelNodes(answer.title));
    title.title = answer.kind === 'channel' ? answer.title : plainLabel(answer.title);
    button.append(title);
    if (answer.detail) {
      const detail = el('span', answer.warn ? 'fd warn' : 'fd');
      detail.textContent = answer.detail;
      button.append(detail);
    }
    return button;
  }

  /** @param {KeyboardEvent} event */
  function onKey(event) {
    const first = /** @type {HTMLElement | null} */ (answers.querySelector('button'));
    if (event.key === 'Escape' && input.value) {
      event.preventDefault();
      event.stopPropagation();
      clear();
    } else if (event.key === 'Enter' && query.trim()) {
      event.preventDefault();
      first?.click();
    } else if (event.key === 'ArrowDown' && query.trim()) {
      event.preventDefault();
      first?.focus();
    }
  }

  /** Empty the field; `notify` false keeps it from telling the tree. */
  function clear(notify = true) {
    input.value = '';
    setQuery('', notify);
  }

  return { field, answers, dress, clear };
}
