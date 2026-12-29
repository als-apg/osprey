// @ts-check
/* OSPREY Web Terminal — Settings page: the tree of everything in Settings
 *
 * The left pane's table of contents, an ARIA tree that works from the keyboard
 * alone: the arrow keys move between the rows shown and fold or unfold them,
 * Home and End go to the first and last row, Enter and Space select.
 *
 * Its top level is the first screen's rows in their served order, then a rule,
 * then the change-request rows the overview serves (a login's own requests
 * while it has any, the admin's incoming always) and, last, the proposed
 * changes while the tray holds any line. Assistant opens to the Instructions,
 * the Helpers and the Skills; each text opens to its parts, one row a part
 * (its opening heading, else its plain title), the part's other headings
 * nested under it; the Instructions' parts sit under their group's row, the
 * group rows in the served groups' order and the parts under each in reading
 * order. A section's own groups, registered by the section, are its children.
 *
 * A row is one name on one line, its tooltip the whole name. At its right edge
 * it carries at most one thing: a count (a whole text's words with the served
 * unit, as in "3,541 w", the texts under Helpers and Skills, a section's
 * served count), or its one served mark. A
 * folded row whose parts below carry a change shows one dot instead. A run of
 * parts not here for the login is one greyed row with its served label and
 * count, its reasons in the tooltip; so is each skill the login's build does
 * not include, under Skills, which counts only the skills the render holds.
 * Every word, mark and flag is served; the
 * tree composes none.
 *
 * The marks are read from the assistant payload: once per opening, and again
 * after every change to the proposed lines and every refresh frame.
 *
 * A search field sits above the tree. While it holds text its answers stand
 * in for the rows: Channels (the index's and the channels the table does not
 * list, the field's text itself among them when it names an unknown one),
 * Permissions, Helpers, Skills and the headings in the texts. Choosing an
 * answer clears the field and opens the answer's target, which selects its
 * row; clearing the field shows the tree again with its selection as it was.
 */

import { fetchJSON } from '../api.js';
import { el } from '/design-system/js/dom.js';
import { draftLines, ensureDraft, subscribeDraft } from './draft.js';
import { createFinder, labelNodes, plainLabel } from './search.js';

/** The id the proposed changes' view is registered under (tray.js). */
const PROPOSED_VIEW = 'tray';

/** The rows that sit below the rule, after every section. */
const REQUEST_ROWS = new Set(['requests', 'incoming']);

/** The fields of a target that name a place within its section. */
export const TARGET_FIELDS = /** @type {const} */ (['name', 'kind', 'part', 'heading']);

/**
 * Whether the target `own` says everything `target` does: the same section,
 * and every field `target` sets set alike, so selecting `own` is no more than
 * selecting `target`.
 * @param {import('./page.js').SettingsTarget | null | undefined} own
 * @param {import('./page.js').SettingsTarget} target
 */
export function covers(own, target) {
  if (!own || own.section !== target.section) return false;
  return TARGET_FIELDS.every((key) => !target[key] || own[key] === target[key]);
}

/**
 * One part of a text as the assistant payload serves it.
 * @typedef {{
 *   name: string,
 *   title?: string | null,
 *   shown: string,
 *   group?: string,
 *   mark?: { kind: string, word: string } | null,
 *   change?: string | null,
 *   outline?: Array<{ level: number, heading: string }>,
 *   gap?: { label: string, count: number, reasons: string[] },
 * }} TextPart
 */

/**
 * The fields of the assistant payload the tree reads.
 * @typedef {{
 *   tabs?: Record<string, { label: string }>,
 *   instructions?: { groups?: Record<string, { label: string }> },
 *   captions?: { not_here?: string },
 *   texts?: Array<{ kind: string, name: string, words?: number, parts?: TextPart[] }>,
 *   skills_left_out?: Array<{ name: string, gap: NonNullable<TextPart['gap']> }>,
 * }} AssistantTree
 */

/**
 * A child row a section registers: its groups, which scroll its screen. A
 * group's `kids` are the entries within it, each with the `kind` its target
 * names it by and a screen of its own; the group counts them.
 * @typedef {{ name: string, label: string, kind?: string, kids?: TreeChild[] }} TreeChild
 */

/**
 * One row of the tree.
 * @typedef {{
 *   id: string,
 *   label: string,
 *   parent: TreeNode | null,
 *   kids: TreeNode[],
 *   depth: number,
 *   target: import('./page.js').SettingsTarget | null,
 *   screen: string,
 *   anchor: string | null,
 *   count: string,
 *   mark: { word: string, kind: string } | null,
 *   change: boolean,
 *   absent: boolean,
 *   tip: string,
 *   rule?: boolean,
 * }} TreeNode
 */

/**
 * The scroll anchor of a text's part, or of a heading within it: the
 * `data-toc` value the text pane marks it with.
 * @param {string} part
 * @param {string} [heading]
 */
export function textAnchor(part, heading) {
  return heading ? `part:${part}/${heading}` : `part:${part}`;
}

/**
 * The scroll anchor of an Instructions group's opening.
 * @param {string} group  its key in the served groups
 */
export function groupAnchor(group) {
  return `group:${group}`;
}

/**
 * The screen a target opens in the right pane, when the tree cannot name its
 * row: its section, and the kind and name of the entry within it.
 * @param {import('./page.js').SettingsTarget | null | undefined} target
 */
export function screenOf(target) {
  if (!target) return 'home';
  return [target.section, target.kind ?? '', target.name ?? ''].join('|');
}

/**
 * Build the tree into `container`.
 * @param {HTMLElement} container  the left pane
 * @param {{
 *   select: (node: TreeNode) => void,
 *   children?: (overview: import('./page.js').SettingsOverview) => Promise<Map<string, TreeChild[]>>,
 *   loadAssistant?: () => Promise<AssistantTree>,
 *   lookup?: (q: string, signal: AbortSignal) => Promise<import('./search.js').NotListed>,
 *   open?: (target: import('./page.js').SettingsTarget) => void,
 * }} options  `lookup` reads the channels the table does not list for the
 *   search field's text; `open` opens a search answer's target, by default
 *   by selecting the row that names it
 */
export function createTree(container, options) {
  const loadAssistant = options.loadAssistant ?? (() => fetchJSON('/api/settings/assistant'));
  const childrenOf = options.children ?? (() => Promise.resolve(new Map()));
  const tree = el('div', 'settings-tree');
  tree.setAttribute('role', 'tree');
  tree.addEventListener('keydown', onKey);
  tree.addEventListener('click', onClick);
  // The search field above the tree; its answers stand in for the rows while it holds text.
  const finder = createFinder({
    overview: () => overview,
    lookup: options.lookup,
    choose,
    searching(on) {
      tree.hidden = on;
      if (on) return;
      draw();
      rowFor(currentId)?.scrollIntoView?.({ block: 'nearest' });
    },
  });
  const box = el('div', 'settings-tree-box');
  box.append(finder.field, finder.answers, tree);

  /** @type {import('./page.js').SettingsOverview | null} */
  let overview = null;
  /** @type {AssistantTree | null} */
  let assistant = null;
  /** @type {Map<string, TreeChild[]>} */
  let children = new Map();
  /** @type {Promise<void> | null} */
  let loading = null;
  /** @type {(() => void) | null} */
  let stopDraft = null;
  /** @type {TreeNode[]} */
  let nodes = [];
  /** @type {Map<string, TreeNode>} */
  let byId = new Map();
  /** The rows unfolded, by id; Assistant starts unfolded. */
  let unfolded = new Set(['s:assistant']);
  /** The row the selection or the reading sits on, and the row that takes the focus. */
  /** @type {string | null} */
  let currentId = null;
  /** @type {string | null} */
  let focusId = null;

  /**
   * The assistant payload, when the overview has an Assistant row; undefined
   * when it cannot be read.
   * @param {import('./page.js').SettingsOverview} data
   */
  async function readAssistant(data) {
    if (!data.rows.some((row) => row.id === 'assistant')) return null;
    const served = await loadAssistant().catch(() => undefined);
    return served && typeof served === 'object' ? served : served === undefined ? undefined : null;
  }

  /**
   * Read what the tree needs past the overview, once per opening, and follow
   * the proposed lines: every change to them and every refresh frame reads
   * the marks again, while the login can stage.
   * @param {import('./page.js').SettingsOverview} data
   * @returns {Promise<void>}
   */
  function load(data) {
    if (overview !== data) loading = null;
    overview = data;
    if (!loading) {
      loading = Promise.all([readAssistant(data), childrenOf(data).catch(() => new Map())]).then(
        ([served, kids]) => {
          assistant = served ?? null;
          children = kids;
          build();
        }
      );
      if (!stopDraft && data.changes?.can_stage) {
        stopDraft = subscribeDraft(() => void reread());
        void ensureDraft().catch(() => {});
      }
    }
    return loading;
  }

  /** Read the assistant payload again and redraw the rows with its marks. */
  async function reread() {
    const data = overview;
    if (!data) return;
    const served = await readAssistant(data);
    if (overview !== data) return;
    if (served !== undefined) assistant = served;
    build();
    draw();
  }

  /**
   * Add a row under `parent`; a row with no screen of its own opens its target's.
   * @param {TreeNode | null} parent
   * @param {string} id
   * @param {string} label
   * @param {import('./page.js').SettingsTarget | null} target
   * @param {Partial<TreeNode>} [extra]
   * @returns {TreeNode}
   */
  function add(parent, id, label, target, extra = {}) {
    /** @type {TreeNode} */
    const node = {
      id,
      label,
      target,
      screen: parent && extra.anchor ? parent.screen : screenOf(target),
      anchor: null,
      count: '',
      mark: null,
      change: false,
      absent: false,
      tip: label,
      ...extra,
      parent,
      kids: [],
      depth: parent ? parent.depth + 1 : 0,
    };
    nodes.push(node);
    byId.set(id, node);
    parent?.kids.push(node);
    return node;
  }

  /** @param {import('./search.js').OverviewRow} row */
  function sectionRow(row) {
    const node = add(null, `s:${row.id}`, row.label, { section: row.id });
    if (typeof row.count === 'number' && row.count > 0 && row.id !== 'permissions')
      node.count = String(row.count);
    return node;
  }

  /** Lay the rows out from the overview, the assistant payload and the children. */
  function build() {
    nodes = [];
    byId = new Map();
    if (!overview) return;
    for (const row of overview.rows.filter((r) => !REQUEST_ROWS.has(r.id))) {
      const node = sectionRow(row);
      if (row.id === 'assistant') assistantRows(node);
      for (const child of children.get(row.id) ?? []) childRows(node, row.id, child);
    }
    const below = overview.rows.filter((r) => REQUEST_ROWS.has(r.id));
    const proposed = overview.changes?.can_stage ? draftLines().length : 0;
    if (below.length || proposed) add(null, '-rule', '', null, { rule: true });
    below.forEach(sectionRow);
    if (proposed) {
      const words = /** @type {Record<string, any>} */ (overview.frame ?? {});
      add(null, `v:${PROPOSED_VIEW}`, String(words.proposed_changes ?? ''), {
        section: PROPOSED_VIEW,
      }).count = String(proposed);
    }
  }

  /**
   * A section's child row and the entries within it: a group scrolls its
   * section's screen; an entry with a kind opens its own.
   * @param {TreeNode} parent
   * @param {string} section
   * @param {TreeChild} child
   */
  function childRows(parent, section, child) {
    const id = `${parent.id}|c:${child.name}`;
    const node = child.kind
      ? add(parent, id, child.label, { section, kind: child.kind, name: child.name })
      : add(parent, id, child.label, { section, name: child.name }, { anchor: child.name });
    const kids = Array.isArray(child.kids) ? child.kids : [];
    if (kids.length) node.count = String(kids.length);
    for (const kid of kids) childRows(node, section, kid);
  }

  /** @param {TreeNode} top  the Assistant row */
  function assistantRows(top) {
    const texts = Array.isArray(assistant?.texts) ? assistant.texts : [];
    const tabs = assistant?.tabs ?? {};
    const instructions = texts.find((t) => t.kind === 'instructions');
    if (instructions) textRows(instructions, top, tabs.instructions?.label ?? instructions.name);
    for (const kind of ['helper', 'skill']) {
      const ofKind = texts.filter((t) => t.kind === kind);
      const leftOut = kind === 'skill' ? (assistant?.skills_left_out ?? []) : [];
      const tab = tabs[`${kind}s`];
      if (!(ofKind.length || leftOut.length) || !tab) continue;
      const group = add(top, `a:${kind}s`, tab.label, { section: 'assistant', kind });
      // The count is of the texts the render holds; a greyed row is none.
      if (ofKind.length) group.count = String(ofKind.length);
      for (const text of ofKind) textRows(text, group, text.name);
      for (const skill of leftOut) leftOutRow(skill, group);
    }
  }

  /**
   * A skill this login's build does not include: one greyed row under Skills,
   * its served reason in the tooltip, opening the Skills list.
   * @param {{ name: string, gap: NonNullable<TextPart['gap']> }} skill
   * @param {TreeNode} parent  the Skills row
   */
  function leftOutRow(skill, parent) {
    const why = [assistant?.captions?.not_here, skill.gap.reasons.join('; ')].filter(Boolean);
    add(parent, `${parent.id}|x:${skill.name}`, skill.gap.label, parent.target, {
      absent: true,
      tip: why.length ? `${skill.gap.label}: ${why.join(' ')}` : skill.gap.label,
    });
  }

  /**
   * A whole text's row, the Instructions' group rows and the parts under them.
   * @param {NonNullable<AssistantTree['texts']>[number]} text
   * @param {TreeNode} parent
   * @param {string} label
   */
  function textRows(text, parent, label) {
    const kind = text.kind;
    const base = {
      section: 'assistant',
      kind,
      ...(kind === 'instructions' ? {} : { name: text.name }),
    };
    const whole = add(parent, `t:${kind}:${text.name}`, label, base);
    if (typeof text.words === 'number') {
      const unit = String(overview?.frame?.words_unit ?? '');
      whole.count = [text.words.toLocaleString('en-US'), unit].filter(Boolean).join(' ');
    }
    const groups = assistant?.instructions?.groups ?? {};
    const parts = Array.isArray(text.parts) ? text.parts : [];
    // The group rows stand in the served groups' order, each over its parts in
    // reading order; the text itself keeps its reading order.
    for (const [key, group] of Object.entries(groups))
      if (parts.some((part) => part.group === key))
        add(whole, `${whole.id}|g:${key}`, group.label, base, { anchor: groupAnchor(key) });
    for (const part of parts) {
      const under = (part.group && byId.get(`${whole.id}|g:${part.group}`)) || whole;
      partRows(part, under, `${whole.id}|p:${part.name}`, { ...base, part: part.name });
    }
  }

  /**
   * One part's row (a greyed row for a run not here), its other headings
   * nested under it as they nest among themselves.
   * @param {TextPart} part
   * @param {TreeNode} parent
   * @param {string} id
   * @param {import('./page.js').SettingsTarget} target
   */
  function partRows(part, parent, id, target) {
    const anchor = textAnchor(part.name);
    const gap = part.shown === 'gap' ? part.gap : null;
    if (gap) {
      const why = [assistant?.captions?.not_here, gap.reasons.join('; ')].filter(Boolean);
      add(parent, id, gap.label, target, {
        anchor,
        absent: true,
        count: gap.count > 1 ? String(gap.count) : '',
        tip: why.length ? `${gap.label}: ${why.join(' ')}` : gap.label,
      });
      return;
    }
    const outline = Array.isArray(part.outline) ? part.outline : [];
    const opening = part.title ? null : (outline[0] ?? null);
    const row = add(parent, id, part.title || opening?.heading || part.name, target, {
      anchor,
      mark: part.mark ? { word: part.mark.word, kind: part.mark.kind } : null,
      change: Boolean(part.change),
    });
    /** @type {Array<{ level: number, node: TreeNode }>} */
    const stack = [];
    for (const [i, entry] of outline.entries()) {
      if (entry === opening) continue;
      while (stack.length && stack[stack.length - 1].level >= entry.level) stack.pop();
      const under = stack.length ? stack[stack.length - 1].node : row;
      const heading = entry.heading;
      const node = add(
        under,
        `${id}|h:${i}`,
        heading,
        { ...target, heading },
        {
          anchor: textAnchor(part.name, heading),
        }
      );
      stack.push({ level: entry.level, node });
    }
  }

  /** @param {TreeNode} node @returns {boolean} whether a part below carries a change */
  function changeBelow(node) {
    return node.kids.some((kid) => kid.change || changeBelow(kid));
  }

  /** @param {TreeNode} node */
  function shown(node) {
    for (let p = node.parent; p; p = p.parent) if (!unfolded.has(p.id)) return false;
    return true;
  }

  /** @param {TreeNode} node @returns {TreeNode | null} the row it shows as when folded away */
  function shownAncestor(node) {
    /** @type {TreeNode | null} */
    let n = node;
    while (n && !shown(n)) n = n.parent;
    return n;
  }

  /** The row the highlight sits on. */
  function highlighted() {
    const cur = currentId ? byId.get(currentId) : null;
    return cur ? shownAncestor(cur) : null;
  }

  /** Draw the rows into the pane, keeping the focus where it was. */
  function draw() {
    const words = /** @type {Record<string, any>} */ (overview?.frame ?? {});
    if (words.tree) tree.setAttribute('aria-label', String(words.tree));
    const hadFocus = tree.contains(document.activeElement);
    const rows = nodes.filter(shown);
    if (!rows.some((n) => n.id === focusId && !n.rule))
      focusId = highlighted()?.id ?? rows.find((n) => !n.rule)?.id ?? null;
    const on = highlighted();
    tree.replaceChildren(...rows.map((node) => rowEl(node, words, node === on)));
    finder.dress(words);
    if (!box.isConnected) container.replaceChildren(box);
    if (hadFocus) focusRow(focusId);
  }

  /**
   * Open an answer's target: the field empties, the tree returns and the
   * target's row takes the selection.
   * @param {import('./page.js').SettingsTarget} target
   */
  function choose(target) {
    finder.clear();
    if (options.open) {
      options.open(target);
      return;
    }
    const node = find(target);
    if (node && covers(node.target, target)) {
      options.select(node);
      return;
    }
    // The row nearest the target, standing for the target itself: its screen
    // is the target's, so the section's detail opens on the entry named.
    /** @type {TreeNode} */
    const stand = node
      ? { ...node, target, screen: screenOf(target) }
      : {
          id: '',
          label: '',
          parent: null,
          kids: [],
          depth: 0,
          target,
          screen: screenOf(target),
          anchor: null,
          count: '',
          mark: null,
          change: false,
          absent: false,
          tip: '',
        };
    options.select(stand);
  }

  /**
   * @param {TreeNode} node
   * @param {Record<string, any>} words
   * @param {boolean} on  whether the highlight sits on it
   */
  function rowEl(node, words, on) {
    const row = el('div', node.rule ? 'tsep' : `tr${node.depth ? '' : ' top'}`);
    if (node.rule) {
      row.setAttribute('role', 'none');
      return row;
    }
    row.classList.toggle('absent', node.absent);
    const siblings = node.parent ? node.parent.kids : nodes.filter((n) => !n.parent && !n.rule);
    const open = unfolded.has(node.id);
    for (const [name, value] of Object.entries({
      role: 'treeitem',
      'data-node': node.id,
      'aria-level': node.depth + 1,
      'aria-setsize': siblings.length,
      'aria-posinset': siblings.indexOf(node) + 1,
      'aria-selected': on,
    }))
      row.setAttribute(name, String(value));
    row.style.setProperty('--depth', String(node.depth));
    row.tabIndex = node.id === focusId ? 0 : -1;
    const dis = el('span', node.kids.length ? 'dis' : 'dis none');
    dis.setAttribute('aria-hidden', 'true');
    if (node.kids.length) {
      row.setAttribute('aria-expanded', String(open));
      dis.title = String((open ? words.fold : words.unfold) ?? '');
    }
    const name = el('span', 'tt');
    name.replaceChildren(...labelNodes(node.label));
    name.title = plainLabel(node.tip);
    row.append(dis, name);
    const dot = !node.mark && node.kids.length > 0 && !open && changeBelow(node);
    const end = node.mark ? `mk ${node.mark.kind}` : dot ? 'mk dot' : node.count ? 'cnt' : '';
    if (!end) return row;
    const tail = el('span', end);
    if (dot) {
      tail.title = String(words.change_below ?? '');
      row.setAttribute('aria-description', tail.title);
    } else tail.textContent = node.mark?.word ?? node.count;
    row.append(tail);
    return row;
  }

  /** @param {string | null} id @returns {HTMLElement | undefined} */
  function rowFor(id) {
    return /** @type {HTMLElement[]} */ ([...tree.querySelectorAll('[role="treeitem"]')]).find(
      (r) => r.dataset.node === id
    );
  }

  /** @param {string | null} id */
  function focusRow(id) {
    const row = rowFor(id);
    if (!row) return;
    for (const r of /** @type {NodeListOf<HTMLElement>} */ (
      tree.querySelectorAll('[role="treeitem"]')
    ))
      r.tabIndex = r === row ? 0 : -1;
    focusId = id;
    row.focus();
    row.scrollIntoView?.({ block: 'nearest' });
  }

  /** @param {TreeNode} node @param {boolean} open */
  function setOpen(node, open) {
    if (!node.kids.length || unfolded.has(node.id) === open) return;
    if (open) unfolded.add(node.id);
    else unfolded.delete(node.id);
    focusId = node.id;
    draw();
  }

  /** @param {Event} event */
  function rowOf(event) {
    const row = /** @type {HTMLElement} */ (event.target).closest?.('[role="treeitem"]');
    return byId.get(/** @type {HTMLElement | null} */ (row)?.dataset.node ?? '') ?? null;
  }

  /** @param {MouseEvent} event */
  function onClick(event) {
    const node = rowOf(event);
    if (!node) return;
    focusId = node.id;
    if (/** @type {HTMLElement} */ (event.target).closest('.dis'))
      setOpen(node, !unfolded.has(node.id));
    else options.select(node);
  }

  /** @param {KeyboardEvent} event */
  function onKey(event) {
    const node = rowOf(event);
    if (!node) return;
    const visible = nodes.filter((n) => !n.rule && shown(n));
    const at = visible.indexOf(node);
    const open = unfolded.has(node.id);
    /** @type {Record<string, () => void>} */
    const keys = {
      ArrowDown: () => focusRow(visible[at + 1]?.id ?? null),
      ArrowUp: () => focusRow(visible[at - 1]?.id ?? null),
      Home: () => focusRow(visible[0]?.id ?? null),
      End: () => focusRow(visible[visible.length - 1]?.id ?? null),
      ArrowRight: () => (open ? focusRow(node.kids[0]?.id ?? null) : setOpen(node, true)),
      ArrowLeft: () =>
        node.kids.length && open ? setOpen(node, false) : focusRow(node.parent?.id ?? null),
      Enter: () => options.select(node),
      ' ': () => options.select(node),
    };
    const act = keys[event.key];
    if (!act) return;
    event.preventDefault();
    focusId = node.id;
    act();
  }

  /**
   * The row a target names: a text's part or heading, a whole text, the
   * Instructions, Helpers or Skills, a section's registered child, a section,
   * or the proposed changes.
   * @param {import('./page.js').SettingsTarget | null | undefined} target
   * @returns {TreeNode | null}
   */
  function find(target) {
    if (!target) return null;
    if (target.section === 'assistant' && target.kind) {
      const whole = target.kind === 'instructions' || Boolean(target.name);
      const texts = nodes.filter(
        (n) =>
          n.id.startsWith(`t:${target.kind}:`) &&
          !n.anchor &&
          (target.kind === 'instructions' || !target.name || n.target?.name === target.name)
      );
      for (const text of target.part ? texts : []) {
        const part = byId.get(`${text.id}|p:${target.part}`);
        if (!part) continue;
        const heading = target.heading
          ? descendants(part).find((n) => n.label === target.heading)
          : null;
        return heading ?? part;
      }
      const found = whole ? texts[0] : byId.get(`a:${target.kind}s`);
      if (found) return found;
    }
    const top = byId.get(`s:${target.section}`) ?? byId.get(`v:${target.section}`) ?? null;
    return (target.name && byId.get(`${top?.id}|c:${target.name}`)) || top;
  }

  /** @param {TreeNode} node @returns {TreeNode[]} */
  function descendants(node) {
    return node.kids.flatMap((kid) => [kid, ...descendants(kid)]);
  }

  /**
   * Put the selection on `node` (none for the overview): unfold its
   * ancestors, and a whole text to its parts, and bring its row into view.
   * @param {TreeNode | null} node
   */
  function select(node) {
    currentId = node?.id ?? null;
    for (let p = node?.parent ?? null; p; p = p.parent) unfolded.add(p.id);
    if (node?.id.startsWith('t:') && !node.anchor) unfolded.add(node.id);
    if (node) focusId = node.id;
    draw();
    rowFor(currentId)?.scrollIntoView?.({ block: 'nearest' });
  }

  /**
   * Move the highlight to the row of the anchor being read on `screen`, or to
   * the screen's own row when none is.
   * @param {string} screen
   * @param {string | null} anchor
   */
  function track(screen, anchor) {
    const row =
      (anchor && nodes.find((n) => n.screen === screen && n.anchor === anchor)) ||
      nodes.find((n) => n.screen === screen && !n.anchor);
    if (!row || row.id === currentId) return;
    currentId = row.id;
    const on = highlighted()?.id;
    for (const r of /** @type {NodeListOf<HTMLElement>} */ (
      tree.querySelectorAll('[role="treeitem"]')
    ))
      r.setAttribute('aria-selected', String(r.dataset.node === on));
  }

  /** @param {TreeNode | null} node @returns {string[]} the labels from the top down to it, as plain words */
  function pathOf(node) {
    return node ? [...pathOf(node.parent), plainLabel(node.label)] : [];
  }

  /** Forget the opening: the payloads, the rows and the draft subscription. */
  function reset() {
    stopDraft?.();
    stopDraft = overview = assistant = loading = currentId = focusId = null;
    children = new Map();
    nodes = [];
    byId = new Map();
    unfolded = new Set(['s:assistant']);
    tree.replaceChildren();
    finder.clear(false);
    tree.hidden = false;
  }

  return { load, find, select, track, pathOf, reset, draw, element: box };
}
