// @ts-check
/* OSPREY Web Terminal — Settings page: one whole text in the right pane
 *
 * A text the assistant or one of its helpers reads (the Instructions, a
 * helper's text, a skill's text) is shown whole, in reading order, in one
 * column of 70 to 90 characters. The title row over the pane names it: the
 * path line (Settings › Assistant › Helpers), the text's own title with its
 * kind beside it, and the Formatted | Markdown switch at its right. Under it
 * stand two short header lines, never more and never cut, both served: what
 * the text does, then who reads it, when, and about how many words. The
 * switch's choice is remembered per login under the page's scoped storage
 * key, so two logins on one browser keep their own.
 *
 * Formatted draws each part through renderMarkdownInto, the one marked and
 * DOMPurify boundary: script, event attributes and raw HTML in a text render
 * inert. Markdown shows the text as written, as text only.
 *
 * Each part carries its quiet caption where there is something to say: its
 * plain title when it has no heading, where it comes from, the settings a
 * made-from-settings part is made from (the part shaded, with no editor), the
 * settings its filled-in values come from, the condition it is placed under,
 * the other texts that read it, and why it is not here (greyed). A run of
 * parts not here for this login is one greyed line, its served sentence with
 * the reasons in its tooltip. A part with nothing to show draws no box at all.
 *
 * Scrolling belongs to the page: every part, every heading within it and
 * every Instructions group opening carries the `data-toc` anchor its tree row
 * names (textAnchor, groupAnchor), and the page scrolls to the anchor chosen
 * and moves the tree's highlight with the reading position. Every word is
 * served: the header from the text, the caption lead-ins from the assistant
 * payload, the switch's and the editor's words from the overview's frame
 * words, the add button's from the overview's changes copy.
 *
 * A login that can stage gets a quiet edge on each part it may propose,
 * shown only while the pointer or the keyboard focus is on the part:
 * "Request a change" for a regular login, "Change the text" for the admin,
 * neither a filled button. It opens the part's raw Markdown in place,
 * fill-ins as written, and stages it as the part's own line (the handle the
 * payload serves: the whole deployment's text, or this login's own). A part
 * made from settings says to change those settings instead; a part not here
 * has no editor. An edit not yet staged is guarded: closing the panel or a
 * selection that replaces the pane asks first with the served sentence. Once
 * staged, the part offers "Edit again", its before and after through the
 * shared diff renderer, and Undo. A safety part says the admin types its
 * name to accept the change; the accept itself asks for it.
 */

import { el } from '/design-system/js/dom.js';
import { scopedStorageKey } from '/design-system/js/storage-scope.js';
import { renderMarkdownInto } from '../chat-markdown.js';
import { renderDiff, hasDiff } from './diff.js';
import { draftLine, followDraft, removeLine, stageError, stageLine, stagedValue } from './draft.js';
import { drawerBinder, registerSettingsGuard, textEl } from './page.js';
import { groupAnchor, textAnchor } from './tree.js';

/** The storage key, before its login scope, the Formatted | Markdown choice is kept under. */
export const TEXT_VIEW_KEY = 'osprey-settings-text-view';

/** The two ways a text is shown; the first is the default. */
const TEXT_VIEWS = /** @type {const} */ (['formatted', 'markdown']);

/** The separator between the items of one caption. */
const CAPTION_SEPARATOR = ' · ';

/** The kinds of part with words of their own to draw. */
const MADE = 'settings';
const ABSENT = 'absent';
const GAP = 'gap';

/**
 * @typedef {{ name: string | null, audience: string | null, read: string | null }} OtherReader
 * @typedef {{
 *   origin: string | null,
 *   only_with: string | null,
 *   absent: string | null,
 *   settings: string[],
 *   fills: string[],
 *   also_read_by: OtherReader[],
 * }} Caption
 * @typedef {{
 *   name: string,
 *   title?: string | null,
 *   shown: string,
 *   group?: string,
 *   caption?: Caption,
 *   mark?: { kind: string, word: string } | null,
 *   change?: string | null,
 *   outline?: Array<{ level: number, heading: string }>,
 *   gap?: { label: string, count: number, reasons: string[], line?: string },
 * }} Part
 * @typedef {{ does: string, who: string }} TextHeader
 * @typedef {{
 *   kind: string,
 *   name: string,
 *   title?: string,
 *   kind_word?: string,
 *   path?: string[],
 *   header: TextHeader,
 *   words?: number,
 *   parts: Part[],
 * }} WholeText
 * @typedef {{
 *   name: string,
 *   body: string,
 *   origin?: string,
 *   drift?: string | null,
 *   safety?: string | null,
 *   change?: import('./draft.js').RowChange | null,
 * }} TextItem
 * @typedef {{
 *   instructions: { items: TextItem[], groups?: Record<string, { label: string }> },
 *   captions?: { also_read_by?: string, not_here?: string, fills?: string },
 *   texts?: WholeText[],
 * }} TextsPayload
 * @typedef {{
 *   path?: { home?: string, separator?: string },
 *   show_the_text?: string,
 *   formatted?: string,
 *   markdown?: string,
 *   request_a_change?: string,
 *   change_the_text?: string,
 *   edit_again?: string,
 *   undo?: string,
 *   before_after?: string,
 *   hide_before_after?: string,
 *   made_from_settings?: string,
 *   editing?: string,
 *   no_change_yet?: string,
 *   cancel?: string,
 *   safety?: string,
 *   unsaved?: string,
 * }} TextWords
 * @typedef {import('./draft.js').ChangesOverview} ChangesOverview
 */

/**
 * What a drawn text's parts are drawn with: the frame words, the overview's
 * changes (null when the login stages nothing) and the redraw of its parts.
 * @typedef {{ key: string, words: TextWords, changes: ChangesOverview | null, redraw: () => void }} Drawing
 */

/**
 * The open editor: the part's handle, the Markdown it opened with, the
 * Markdown typed so far, the text and the pane it stands in. The panel's
 * guards read it, so only one part is edited at a time.
 * @typedef {{
 *   handle: string,
 *   text: string,
 *   opened: string,
 *   value: string,
 *   body: HTMLElement,
 *   words: TextWords,
 * }} Editor
 */

/** @type {Editor | null} */
let editor = null;

/** Handles whose before and after the person chose to hide. @type {Set<string>} */
const hiddenDiffs = new Set();

/** Whether the open edit differs from what it opened with, in a pane still shown. */
function unsaved() {
  return Boolean(editor && editor.body.isConnected && editor.value !== editor.opened);
}

/**
 * Whether the pane may lose the open edit: none is unsaved, or the person
 * discards it.
 * @returns {boolean}
 */
export function mayLeaveText() {
  if (!unsaved()) return true;
  if (!confirm(String(editor?.words.unsaved))) return false;
  editor = null;
  return true;
}

/** Forget the open edit and the hidden before-and-afters (a new page, or a test). */
export function resetTextEditor() {
  editor = null;
  hiddenDiffs.clear();
}

/**
 * Bind the drawer around a body once: closing it asks before dropping an
 * unsaved edit, and a closed drawer forgets the edit.
 */
const bindDrawer = drawerBinder(() => {
  editor = null;
}, mayLeaveText);

/**
 * The whole text a target names: the Instructions by kind, a helper's or
 * skill's text by kind and name, and a target naming only a part by the text
 * of its kind holding that part.
 * @param {TextsPayload} data
 * @param {{ kind?: string, name?: string, part?: string }} target
 * @returns {WholeText | null}
 */
export function textOf(data, target) {
  const texts = Array.isArray(data.texts) ? data.texts : [];
  const ofKind = texts.filter((text) => text.kind === target.kind);
  if (target.kind === 'instructions') return ofKind[0] ?? null;
  if (target.name) return ofKind.find((text) => text.name === target.name) ?? null;
  if (target.part) {
    return ofKind.find((text) => text.parts.some((part) => part.name === target.part)) ?? null;
  }
  return null;
}

/**
 * The way texts are shown for this login: the stored choice, else Formatted.
 * @returns {typeof TEXT_VIEWS[number]}
 */
export function textView() {
  let stored = null;
  try {
    stored = localStorage.getItem(scopedStorageKey(TEXT_VIEW_KEY));
  } catch {
    stored = null;
  }
  return TEXT_VIEWS.find((view) => view === stored) ?? TEXT_VIEWS[0];
}

/** @param {string} view */
function keepTextView(view) {
  try {
    localStorage.setItem(scopedStorageKey(TEXT_VIEW_KEY), view);
  } catch {
    // A browser that keeps nothing shows Formatted next time.
  }
}

/**
 * The header's two served lines: what the text does, then who reads it, when
 * and about how many words. A line is never cut.
 * @param {TextHeader} header
 * @returns {HTMLElement}
 */
function headerOf(header) {
  const head = el('div', 'text-head');
  if (header.does) head.appendChild(textEl(header.does, 'text-does'));
  if (header.who) head.appendChild(textEl(header.who, 'text-who'));
  return head;
}

/**
 * Dress the title row over `body` for the text: the path line keeps its
 * Settings button and gains the text's steps, the text's title follows with
 * its kind beside it, and the switch stands at the right. Without a title
 * row over `body` nothing is dressed.
 * @param {HTMLElement} body
 * @param {WholeText} text
 * @param {TextWords} words
 * @param {HTMLElement} seg
 * @returns {boolean}  whether the switch went into the title row
 */
function dressTitleRow(body, text, words, seg) {
  const head = body.previousElementSibling;
  if (!(head instanceof HTMLElement) || !head.classList.contains('vhead')) return false;
  const path = /** @type {HTMLElement} */ (
    head.querySelector('.settings-path') ?? el('div', 'settings-path')
  );
  for (const node of [...path.children]) if (!node.classList.contains('back')) node.remove();
  for (const step of text.path ?? []) {
    const sep = textEl(words.path?.separator ?? '', 'sep', 'span');
    sep.setAttribute('aria-hidden', 'true');
    path.append(sep, textEl(step, 'step', 'span'));
  }
  const title = el('div', 'text-title');
  title.append(path, textEl(text.title ?? text.name, 't-title text-name', 'span'));
  if (text.kind_word) title.appendChild(textEl(text.kind_word, 'text-kind', 'span'));
  head.classList.add('text-title-row');
  head.replaceChildren(title, seg);
  return true;
}

/**
 * The Formatted | Markdown switch.
 * @param {TextWords} words
 * @param {string} shown
 * @param {(view: string) => void} choose
 * @returns {HTMLElement}
 */
function viewSwitch(words, shown, choose) {
  const seg = el('div', 'osprey-seg text-view');
  seg.setAttribute('role', 'group');
  if (words.show_the_text) seg.setAttribute('aria-label', words.show_the_text);
  for (const view of TEXT_VIEWS) {
    const button = /** @type {HTMLButtonElement} */ (el('button'));
    button.type = 'button';
    button.dataset.view = view;
    button.textContent = words[view] ?? view;
    button.setAttribute('aria-pressed', String(view === shown));
    button.addEventListener('click', () => choose(view));
    seg.appendChild(button);
  }
  return seg;
}

/**
 * The caption over a part: what there is to say about it, each item a served
 * line or a served lead-in with the payload's words after it.
 * @param {Part} part
 * @param {TextItem | undefined} item
 * @param {TextsPayload['captions']} leads
 * @returns {HTMLElement | null}
 */
function captionOf(part, item, leads = {}) {
  const caption = part.caption;
  const outline = Array.isArray(part.outline) ? part.outline : [];
  /** @type {string[]} */
  const said = [];
  if (caption?.origin) said.push(caption.origin);
  if (item?.drift) said.push(item.drift);
  if (part.shown === MADE && caption?.settings.length) {
    said.push(
      item?.origin ? `${item.origin}: ${caption.settings.join(', ')}` : caption.settings.join(', ')
    );
  }
  if (caption?.fills.length) said.push(lead(leads.fills, caption.fills.join(', ')));
  if (caption?.only_with) said.push(caption.only_with);
  const others = (caption?.also_read_by ?? [])
    .map((other) => [other.name ?? other.audience, other.read].filter(Boolean).join(' '))
    .filter(Boolean);
  if (others.length) said.push(lead(leads.also_read_by, others.join('; ')));
  if (part.shown === ABSENT && caption?.absent) said.push(lead(leads.not_here, caption.absent));
  const title = part.title && !outline.length ? part.title : '';
  if (!title && !said.length) return null;
  const cap = el('div', 'text-cap');
  if (title) cap.appendChild(textEl(title, 'ct', 'span'));
  if (said.length) {
    cap.appendChild(
      textEl(`${title ? CAPTION_SEPARATOR : ''}${said.join(CAPTION_SEPARATOR)}`, 'cw', 'span')
    );
  }
  return cap;
}

/**
 * @param {string | undefined} words  a served lead-in
 * @param {string} rest
 */
function lead(words, rest) {
  return words ? `${words} ${rest}` : rest;
}

/** A Markdown heading line, as the payload's outline reads one. */
const HEADING_LINE = /^(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$/;
/** A line opening or closing a fenced code block, whose lines are no headings. */
const FENCE_LINE = /^[ \t]*(`{3,}|~{3,})/;

/**
 * The anchors of a part's headings, in the order the outline lists them; the
 * part's opening heading, which its own row stands for, has none.
 * @param {Part} part
 * @returns {Array<string | null>}
 */
function headingAnchors(part) {
  const outline = Array.isArray(part.outline) ? part.outline : [];
  return outline.map((entry, i) =>
    i === 0 && !part.title ? null : textAnchor(part.name, entry.heading)
  );
}

/**
 * The part's text as it is shown: rendered Markdown, each heading carrying
 * its anchor; or the Markdown as written, each heading line carrying it.
 * @param {Part} part
 * @param {string} body
 * @param {string} view
 * @returns {HTMLElement}
 */
function bodyOf(part, body, view) {
  const anchors = headingAnchors(part);
  if (view === 'markdown') {
    const pre = el('pre', 'text-raw mono');
    let at = 0;
    /** @type {string | null} */
    let fence = null;
    for (const [i, line] of body.split('\n').entries()) {
      const opened = FENCE_LINE.exec(line);
      const isHeading = !opened && !fence && HEADING_LINE.test(line);
      if (opened) {
        const mark = opened[1];
        if (fence === null) fence = mark;
        else if (mark[0] === fence[0] && mark.length >= fence.length) fence = null;
      }
      if (i) pre.appendChild(document.createTextNode('\n'));
      const anchor = isHeading ? anchors[at++] : null;
      if (anchor) {
        const span = textEl(line, 'text-raw-heading', 'span');
        span.dataset.toc = anchor;
        pre.appendChild(span);
      } else {
        pre.appendChild(document.createTextNode(line));
      }
    }
    return pre;
  }
  const out = el('div', 'text-md osprey-md-rendered');
  renderMarkdownInto(out, body);
  const headings = /** @type {NodeListOf<HTMLElement>} */ (
    out.querySelectorAll('h1, h2, h3, h4, h5, h6')
  );
  for (const [i, heading] of [...headings].entries()) {
    const anchor = anchors[i];
    if (anchor) heading.dataset.toc = anchor;
  }
  return out;
}

/**
 * The change a part offers its editor: the part is written, not made from
 * settings or absent, and the login can stage and may propose it. Without
 * the served sentence that guards an unsaved edit no editor is offered.
 * @param {Part} part
 * @param {TextItem | undefined} item
 * @param {Drawing} drawing
 * @returns {import('./draft.js').RowChange | null}
 */
function editableChange(part, item, drawing) {
  if (part.shown === MADE || part.shown === ABSENT || part.shown === GAP) return null;
  const change = item?.change;
  const { changes, words } = drawing;
  if (!changes?.can_stage || !change || change.may_propose !== true || !words.unsaved) return null;
  return change;
}

/**
 * A small button of the part's edge.
 * @param {string} word
 * @param {string} className
 * @param {() => void} act
 * @returns {HTMLButtonElement}
 */
function edgeButton(word, className, act) {
  const button = /** @type {HTMLButtonElement} */ (el('button', `osprey-btn sm ${className}`));
  button.type = 'button';
  button.textContent = word;
  button.addEventListener('click', act);
  return button;
}

/**
 * The drawn part a handle changes.
 * @param {HTMLElement} body
 * @param {string} handle
 * @returns {HTMLElement | null}
 */
function partWith(body, handle) {
  const parts = /** @type {NodeListOf<HTMLElement>} */ (body.querySelectorAll('.text-part'));
  return [...parts].find((section) => section.dataset.handle === handle) ?? null;
}

/**
 * Open the editor on a part: the staged Markdown when a line stands, else the
 * part's raw Markdown. An unsaved edit of another part is asked about first.
 * @param {import('./draft.js').RowChange} change
 * @param {HTMLElement} body
 * @param {Drawing} drawing
 */
function openEditor(change, body, drawing) {
  if (editor?.handle !== change.handle && !mayLeaveText()) return;
  const staged = draftLine(change.handle) ? stagedValue(change.handle) : undefined;
  const opened = typeof staged === 'string' ? staged : String(change.current ?? '');
  editor = {
    handle: change.handle,
    text: drawing.key,
    opened,
    value: opened,
    body,
    words: drawing.words,
  };
  drawing.redraw();
  const area = partWith(body, change.handle)?.querySelector('textarea.text-edit');
  /** @type {HTMLElement | null | undefined} */ (area)?.focus();
}

/**
 * Close the editor and give the focus back to its part.
 * @param {string} handle
 * @param {HTMLElement} body
 * @param {Drawing} drawing
 */
function closeEditor(handle, body, drawing) {
  editor = null;
  drawing.redraw();
  partWith(body, handle)?.focus();
}

/**
 * The edge of a part the login may change: who it is for, and once a line is
 * staged, editing it again, its before and after, and Undo. A staged line
 * whose text this page does not hold (it was staged before the page loaded;
 * the server serves a text line as its diff only) offers no editor, since
 * one would open the source and replace the staged text unseen.
 * @param {import('./draft.js').RowChange} change
 * @param {HTMLElement} body
 * @param {Drawing} drawing
 * @returns {HTMLElement}
 */
function edgeOf(change, body, drawing) {
  const { words, changes } = drawing;
  const edge = el('div', 'text-edge');
  if (editor?.handle === change.handle) {
    edge.appendChild(textEl(words.editing ?? '', 'text-editing sec', 'span'));
    return edge;
  }
  const line = draftLine(change.handle);
  const admin = changes?.admin === true;
  const word = line ? words.edit_again : admin ? words.change_the_text : words.request_a_change;
  if (!line || typeof stagedValue(change.handle) === 'string') {
    edge.appendChild(
      edgeButton(word ?? '', 'ghost text-open', () => openEditor(change, body, drawing))
    );
  }
  if (line) {
    if (hasDiff(line)) {
      const hidden = hiddenDiffs.has(change.handle);
      const toggle = edgeButton(
        (hidden ? words.before_after : words.hide_before_after) ?? '',
        'ghost text-diff-toggle',
        () => {
          if (hidden) hiddenDiffs.delete(change.handle);
          else hiddenDiffs.add(change.handle);
          drawing.redraw();
        }
      );
      toggle.setAttribute('aria-pressed', String(!hidden));
      edge.appendChild(toggle);
    }
    edge.appendChild(
      edgeButton(words.undo ?? '', 'ghost text-undo', () => {
        // A refusal is kept as the part's error, drawn under it on redraw.
        void removeLine(line.id)
          .catch(() => {})
          .finally(() => drawing.redraw());
      })
    );
  }
  return edge;
}

/**
 * The in-place editor: the Markdown in a text area, whether it changed, the
 * safety line of a safety part, then Cancel and the add button, which stays
 * off until the text changed.
 * @param {import('./draft.js').RowChange} change
 * @param {TextItem | undefined} item
 * @param {HTMLElement} body
 * @param {Drawing} drawing
 * @returns {HTMLElement}
 */
function editorOf(change, item, body, drawing) {
  const { words, changes } = drawing;
  const open = /** @type {Editor} */ (editor);
  const box = el('div', 'text-editor');
  const area = /** @type {HTMLTextAreaElement} */ (el('textarea', 'text-edit mono'));
  area.value = open.value;
  area.rows = Math.min(30, open.value.split('\n').length + 2);
  area.spellcheck = false;
  if (words.editing) area.setAttribute('aria-label', words.editing);
  const status = textEl('', 'text-edit-status sec');
  const add = /** @type {HTMLButtonElement} */ (el('button', 'osprey-btn sm primary add-change'));
  add.type = 'button';
  add.textContent = changes?.copy?.tray?.add ?? '';
  const sync = () => {
    const changed = open.value !== open.opened;
    status.textContent = changed ? '' : (words.no_change_yet ?? '');
    add.disabled = !changed;
  };
  area.addEventListener('input', () => {
    open.value = area.value;
    sync();
  });
  sync();
  box.append(area, status);
  if (item?.safety || change.strict) {
    box.appendChild(textEl(words.safety ?? '', 'text-safety warn'));
  }
  const error = stageError(change.handle);
  if (error) box.appendChild(textEl(error, 'line warn stage-error'));
  const cancel = edgeButton(words.cancel ?? '', 'ghost text-cancel', () =>
    closeEditor(change.handle, body, drawing)
  );
  add.addEventListener('click', () => {
    if (add.disabled) return;
    add.disabled = true;
    const value = open.value;
    stageLine(change.handle, value).then(
      () => {
        if (editor === open) closeEditor(change.handle, body, drawing);
      },
      () => {
        if (editor === open) drawing.redraw();
      }
    );
  });
  const acts = el('div', 'text-edit-acts');
  acts.append(cancel, add);
  box.appendChild(acts);
  return box;
}

/**
 * One part: its edge, its caption, then its text, or its editor while open,
 * and its before and after once a line is staged. A part with nothing to
 * show draws nothing.
 * @param {Part} part
 * @param {TextItem | undefined} item
 * @param {TextsPayload['captions']} leads
 * @param {string} view
 * @param {HTMLElement} pane
 * @param {Drawing} drawing
 * @returns {HTMLElement | null}
 */
function partOf(part, item, leads, view, pane, drawing) {
  const caption = captionOf(part, item, leads);
  const body = part.shown === ABSENT ? '' : (item?.body ?? '');
  if (!caption && !body.trim()) return null;
  const section = el('section', 'text-part');
  section.dataset.toc = textAnchor(part.name);
  section.dataset.part = part.name;
  if (part.shown === MADE) section.classList.add('made');
  if (part.shown === ABSENT) section.classList.add('absent');
  const change = editableChange(part, item, drawing);
  if (change) {
    section.dataset.handle = change.handle;
    section.tabIndex = 0;
    section.appendChild(edgeOf(change, pane, drawing));
  } else if (
    part.shown === MADE &&
    drawing.changes?.can_stage &&
    drawing.words.made_from_settings
  ) {
    section.tabIndex = 0;
    const edge = el('div', 'text-edge');
    edge.appendChild(textEl(drawing.words.made_from_settings, 'text-made sec', 'span'));
    section.appendChild(edge);
  }
  if (caption) section.appendChild(caption);
  if (change && editor?.handle === change.handle) {
    section.classList.add('editing');
    section.appendChild(editorOf(change, item, pane, drawing));
    return section;
  }
  if (body.trim()) section.appendChild(bodyOf(part, body, view));
  if (change) {
    const line = draftLine(change.handle);
    if (line && hasDiff(line) && !hiddenDiffs.has(change.handle)) {
      section.appendChild(renderDiff(/** @type {any} */ (line.diff)));
    }
    const error = stageError(change.handle);
    if (error) section.appendChild(textEl(error, 'line warn stage-error'));
  }
  return section;
}

/**
 * The one greyed line standing for a run of parts not here for this login:
 * its served line (the run's name, count and sentence), the reasons in its
 * tooltip.
 * @param {Part} part
 * @param {TextsPayload['captions']} leads
 * @returns {HTMLElement}
 */
function gapOf(part, leads = {}) {
  const gap = part.gap ?? { label: part.name, count: 1, reasons: [] };
  const line = textEl(gap.line ?? gap.label, 'text-gap');
  const why = gap.reasons.join('; ');
  if (why) line.title = lead(leads.not_here, why);
  line.dataset.toc = textAnchor(part.name);
  line.dataset.part = part.name;
  return line;
}

/**
 * The text's parts in reading order, each Instructions group opening where
 * its first part stands.
 * @param {WholeText} text
 * @param {TextsPayload} data
 * @param {string} view
 * @param {HTMLElement} pane
 * @param {Drawing} drawing
 * @returns {HTMLElement}
 */
function docOf(text, data, view, pane, drawing) {
  const doc = el('div', 'text-doc');
  const items = new Map((data.instructions?.items ?? []).map((item) => [item.name, item]));
  const groups = data.instructions?.groups ?? {};
  /** @type {string | null} */
  let group = null;
  for (const part of text.parts) {
    const key = part.group && groups[part.group] ? part.group : null;
    if (key && key !== group) {
      const opening = textEl(groups[key].label, 'text-group');
      opening.dataset.toc = groupAnchor(key);
      doc.appendChild(opening);
    }
    group = key;
    const node =
      part.shown === GAP
        ? gapOf(part, data.captions)
        : partOf(part, items.get(part.name), data.captions, view, pane, drawing);
    if (node) doc.appendChild(node);
  }
  return doc;
}

/**
 * Whether a part of `text` stages under `handle`.
 * @param {WholeText} text
 * @param {TextsPayload} data
 * @param {string} handle
 * @returns {boolean}
 */
function hasPart(text, data, handle) {
  const names = new Set(text.parts.map((part) => part.name));
  return (data.instructions?.items ?? []).some(
    (item) => names.has(item.name) && item.change?.handle === handle
  );
}

/**
 * Draw one whole text into `body`: its title row (the Formatted | Markdown
 * switch at its right, or over the header where `body` has no title row),
 * its header and its parts. Switching redraws the parts and keeps the choice for
 * this login; so does every change of the proposed lines while the text is
 * shown, keeping an open edit. Drawing the same text into the same pane
 * keeps an open edit of one of its parts; drawing anything else drops it,
 * which the panel's guards asked about before the pane was replaced.
 * @param {HTMLElement} body
 * @param {WholeText} text
 * @param {TextsPayload} data
 * @param {TextWords} [words]  the overview's frame words
 * @param {ChangesOverview | null} [changes]  the overview's changes; null stages nothing
 */
export function drawText(body, text, data, words = {}, changes = null) {
  bindDrawer(body);
  const key = `${text.kind}:${text.name}`;
  if (
    editor &&
    !(editor.body === body && editor.text === key && hasPart(text, data, editor.handle))
  ) {
    editor = null;
  }
  const column = el('div', 'settings-text');
  column.dataset.text = key;
  /** @type {string} */
  let view = textView();
  /** @type {Drawing} */
  const drawing = {
    key,
    words,
    changes,
    redraw: () => {
      const active = document.activeElement;
      const typing =
        active instanceof HTMLTextAreaElement &&
        active.classList.contains('text-edit') &&
        doc.contains(active)
          ? { start: active.selectionStart, end: active.selectionEnd }
          : null;
      const next = docOf(text, data, view, body, drawing);
      doc.replaceWith(next);
      doc = next;
      if (typing) {
        const area = /** @type {HTMLTextAreaElement | null} */ (
          next.querySelector('textarea.text-edit')
        );
        area?.focus();
        area?.setSelectionRange(typing.start, typing.end);
      }
    },
  };
  let doc = docOf(text, data, view, body, drawing);
  const seg = viewSwitch(words, view, (chosen) => {
    if (chosen === view) return;
    view = chosen;
    keepTextView(chosen);
    for (const button of /** @type {NodeListOf<HTMLElement>} */ (seg.querySelectorAll('button'))) {
      button.setAttribute('aria-pressed', String(button.dataset.view === chosen));
    }
    drawing.redraw();
  });
  const inTitle = dressTitleRow(body, text, words, seg);
  column.append(headerOf(text.header), ...(inTitle ? [] : [seg]), doc);
  body.replaceChildren(column);
  followDraft(body, changes, () => drawing.redraw());
}

registerSettingsGuard(() => mayLeaveText());
