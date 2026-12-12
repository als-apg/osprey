// @ts-check
/* OSPREY Web Terminal — Settings page: the Notes detail
 *
 * The login's notebook, read from GET /api/settings/notes: the intro, the
 * load-limit warning when the notebook reaches past the point the assistant
 * reads at session start, then every note with its date and its writer
 * ("written by carol", "written by the assistant, approved by carol"), the
 * "read when relevant" mark on a note kept in a page of its own and the
 * "not read at session start" mark on one past the load limit, and the
 * footer "Notes do not change a check or a limit." Every word but the
 * buttons is served.
 *
 * A note is added, edited and deleted in place through the /api/claude-memory
 * routes, by the handle the listing served; each change re-reads the
 * notebook. A 409 means the note changed underneath the page: the notebook is
 * read again and the server's sentence shown. A refused text (422) keeps the
 * editor open with its text and the reason.
 *
 * The settings drawer around the detail is bound once: an unsaved edit asks
 * before the drawer closes, and closing it drops the open edit.
 */

import { fetchJSON, withPrefix } from '../api.js';
import { el } from '/design-system/js/dom.js';
import { createLatestRequest } from '/design-system/js/latest-request.js';
import { renderState } from '/design-system/js/panel-state.js';
import { timeWords } from './live-switches.js';
import { registerSettingsDetail, textEl } from './page.js';

/**
 * One note as `GET /api/settings/notes` serves it.
 * @typedef {{
 *   handle: string,
 *   kind: string,
 *   title: string | null,
 *   summary: string | null,
 *   text: string,
 *   at: number | null,
 *   writer: string | null,
 *   approved_by: string | null,
 *   read_when_relevant: boolean,
 *   past_load_limit: boolean,
 * }} Note
 */

/**
 * `GET /api/settings/notes`.
 * @typedef {{
 *   count: number | null,
 *   value: string | null,
 *   items: Note[],
 *   warning: string | null,
 *   copy: Record<string, string>,
 * }} NotesPayload
 */

/**
 * The settings drawer host, augmented at runtime with an unsaved-changes
 * guard registrar.
 * @typedef {HTMLElement & { registerUnsavedGuard?: (guard: () => boolean) => void }} Drawer
 */

const NOTES_URL = '/api/settings/notes';
const NOTE_ROUTE = '/api/claude-memory';

/**
 * The view currently shown: its body and whether an edit is unsaved. The
 * drawer's guard and close listener read it, so a reopened detail is the one
 * they serve.
 * @type {{ body: HTMLElement, dirty: boolean } | null}
 */
let current = null;

/** Drawers whose close and unsaved-changes guard already serve `current`. */
/** @type {WeakSet<HTMLElement>} */
const boundDrawers = new WeakSet();

/**
 * Bind the drawer around `body` once.
 * @param {HTMLElement} body
 */
function bindDrawer(body) {
  const drawer = /** @type {Drawer | null} */ (
    body.closest('#settings-drawer') ?? document.getElementById('settings-drawer')
  );
  if (!drawer || boundDrawers.has(drawer)) return;
  boundDrawers.add(drawer);
  drawer.addEventListener('drawer:close', () => {
    current = null;
  });
  drawer.registerUnsavedGuard?.(() => {
    if (!current?.dirty || !current.body.isConnected) return true;
    return confirm('You have an unsaved note. Discard it?');
  });
}

/**
 * Send a change to a note; resolves with the answer's status and the
 * server's sentence when it refused.
 * @param {string} url
 * @param {string} method
 * @param {any} [json]
 * @returns {Promise<{ ok: boolean, status: number, detail: string }>}
 */
async function send(url, method, json) {
  /** @type {RequestInit} */
  const init = { method };
  if (json !== undefined) {
    init.headers = { 'Content-Type': 'application/json' };
    init.body = JSON.stringify(json);
  }
  try {
    const resp = await fetch(withPrefix(url), init);
    if (resp.ok) return { ok: true, status: resp.status, detail: '' };
    const answer = await resp.json().catch(() => ({}));
    const detail = typeof answer?.detail === 'string' ? answer.detail : '';
    return { ok: false, status: resp.status, detail };
  } catch (err) {
    return { ok: false, status: 0, detail: err instanceof Error ? err.message : String(err) };
  }
}

/** @param {string} handle */
function noteUrl(handle) {
  return `${NOTE_ROUTE}/${encodeURIComponent(handle)}`;
}

/**
 * The words under a note: its date, and who wrote it.
 * @param {Note} note
 * @param {Record<string, string>} copy
 */
function metaWords(note, copy) {
  const parts = [];
  if (typeof note.at === 'number') parts.push(timeWords(note.at));
  if (note.writer) {
    let who = `${copy.written_by} ${note.writer}`;
    if (note.approved_by) who += `, ${copy.approved_by} ${note.approved_by}`;
    parts.push(who);
  }
  if (note.read_when_relevant) parts.push(copy.read_when_relevant);
  return parts.join(' · ');
}

/**
 * The notebook view of one detail body.
 * @param {HTMLElement} body
 * @param {string} label
 */
function notebookView(body, label) {
  const state = { body, dirty: false };
  current = state;
  /** @type {NotesPayload | null} */
  let data = null;
  /** What is open for editing: a note's handle, 'new', or nothing. */
  /** @type {string | null} */
  let editing = null;
  let draft = '';
  let error = '';
  const reads = createLatestRequest();

  const live = () => body.isConnected && current === state;

  async function read() {
    const token = reads.begin();
    try {
      const answer = await fetchJSON(NOTES_URL, { signal: token.signal });
      if (!token.isCurrent() || !body.isConnected) return;
      data = answer;
    } catch {
      if (!token.isCurrent() || !body.isConnected) return;
      body.replaceChildren(textEl(`${label} unavailable.`, 'line sec'));
      return;
    }
    draw();
  }

  /** @param {string | null} handle  @param {string} text */
  function open(handle, text) {
    editing = handle;
    draft = text;
    error = '';
    state.dirty = false;
    draw();
    /** @type {HTMLTextAreaElement | null} */ (body.querySelector('textarea'))?.focus();
  }

  function close() {
    editing = null;
    draft = '';
    state.dirty = false;
  }

  /**
   * Act on a change's answer: a success or a 409 re-reads the notebook; any
   * other refusal keeps the editor open with the reason.
   * @param {{ ok: boolean, status: number, detail: string }} result
   */
  async function settle(result) {
    if (!live()) return;
    if (result.ok) {
      close();
      error = '';
      await read();
      return;
    }
    error = result.detail || `The note could not be changed (HTTP ${result.status}).`;
    if (result.status === 409) {
      close();
      await read();
      return;
    }
    draw();
  }

  async function save() {
    const text = draft.trim();
    if (!text) return;
    const result =
      editing === 'new'
        ? await send(NOTE_ROUTE, 'POST', { text })
        : await send(noteUrl(/** @type {string} */ (editing)), 'PUT', { text });
    await settle(result);
  }

  /** @param {Note} note */
  async function remove(note) {
    if (!confirm('Delete this note?')) return;
    await settle(await send(noteUrl(note.handle), 'DELETE'));
  }

  function editor() {
    const box = el('div', 'limit-editor note-editor');
    const area = /** @type {HTMLTextAreaElement} */ (el('textarea', 'osprey-field-input'));
    area.rows = 4;
    area.value = draft;
    area.addEventListener('input', () => {
      draft = area.value;
      state.dirty = true;
    });
    const acts = el('div', 'acts');
    const saveBtn = textEl('Save', 'osprey-btn sm', 'button');
    saveBtn.addEventListener('click', () => void save());
    const cancelBtn = textEl('Cancel', 'osprey-btn sm', 'button');
    cancelBtn.addEventListener('click', () => {
      close();
      error = '';
      draw();
    });
    acts.append(saveBtn, cancelBtn);
    box.append(area, acts);
    if (error) box.append(textEl(error, 'line warn notes-error'));
    return box;
  }

  /**
   * @param {Note} note
   * @param {Record<string, string>} copy
   */
  function noteEl(note, copy) {
    const item = el('div', 'line note');
    if (note.title) item.append(textEl(note.title, 'note-title'));
    if (note.summary) item.append(textEl(note.summary, 'sec note-summary'));
    if (note.kind !== 'topic' || !note.title) item.append(textEl(note.text, 'note-text'));
    const meta = metaWords(note, copy);
    if (meta) item.append(textEl(meta, 'sec note-meta'));
    if (note.past_load_limit) item.append(textEl(copy.past_load_limit, 'sec warn'));
    const acts = el('div', 'acts');
    const editBtn = textEl('Edit', 'osprey-btn sm', 'button');
    editBtn.addEventListener('click', () => open(note.handle, note.text));
    const deleteBtn = textEl('Delete', 'osprey-btn sm', 'button');
    deleteBtn.addEventListener('click', () => void remove(note));
    acts.append(editBtn, deleteBtn);
    item.append(acts);
    return item;
  }

  function draw() {
    if (!data || !body.isConnected) return;
    const copy = data.copy;
    const nodes = [];
    if (copy.intro) nodes.push(textEl(copy.intro, 'line sec'));
    if (data.warning) nodes.push(textEl(data.warning, 'line warn notes-warning'));
    if (error && editing === null) nodes.push(textEl(error, 'line warn notes-error'));
    if (data.items.length === 0 && editing !== 'new') nodes.push(textEl(copy.empty, 'line sec'));
    for (const note of data.items) {
      nodes.push(editing === note.handle ? editor() : noteEl(note, copy));
    }
    if (editing === 'new') {
      nodes.push(editor());
    } else {
      const add = textEl('Add a note', 'osprey-btn sm', 'button');
      add.addEventListener('click', () => open('new', ''));
      const row = el('div', 'line');
      row.append(add);
      nodes.push(row);
    }
    nodes.push(textEl(copy.footer, 'line sec notes-footer'));
    body.replaceChildren(...nodes);
  }

  renderState(body, { loading: true, message: `Loading ${label}` });
  void read();
}

/**
 * Render the Notes detail into `body`.
 * @param {HTMLElement} body
 * @param {{ label?: string }} [context]
 */
export function renderNotes(body, context = {}) {
  bindDrawer(body);
  notebookView(body, context.label ?? 'Notes');
}

registerSettingsDetail('notes', (body, context) => renderNotes(body, context));
