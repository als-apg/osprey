/* OSPREY Web Terminal — Memory Gallery ("Lab Notebook")
 *
 * Drives the notes view: the settings page's Notes detail mounts it with
 * mountMemoryGallery(), and initMemoryGallery() binds it to a `#tab-memory`
 * panel where one exists.
 * Reads/writes Claude Code native memory files at
 * ~/.claude/projects/<encoded>/memory/*.md via the /api/claude-memory
 * route family.
 *
 * Aesthetic: Lab-notebook with the secondary accent (primary MEMORY.md) and teal
 * (topic files) accents, monospace typography, geometric icons.
 *
 * API endpoints consumed:
 *   GET    /api/claude-memory              -> list all memory files and the MEMORY.md line limits
 *   GET    /api/claude-memory/{filename}   -> read file content
 *   POST   /api/claude-memory              -> create new file
 *   PUT    /api/claude-memory/{filename}   -> update file content
 *   DELETE /api/claude-memory/{filename}   -> delete file
 */

import { fetchJSON, apiRequest } from './api.js';
import { formatBytes } from './activity-log-format.js';
import { escapeHtml, el as _el, debounce } from '/design-system/js/dom.js';
import { createLatestRequest } from '/design-system/js/latest-request.js';
import { renderState } from '/design-system/js/panel-state.js';

// ---- Shared Fetch Cache ---- //

/** @type {Promise<any>|null} */
let _fetchPromise = null;

async function fetchMemoryFilesShared() {
  if (!_fetchPromise) _fetchPromise = fetchJSON('/api/claude-memory'); // fetchJSON prefixes this internally
  return _fetchPromise;
}

function resetFetchCache() {
  _fetchPromise = null;
}

// ---- MemoryGallery Class ---- //

/**
 * The settings drawer host element, augmented at runtime with an
 * unsaved-changes guard registrar (see initMemoryGallery).
 * @typedef {HTMLElement & {
 *   registerUnsavedGuard: (guard: () => boolean) => void,
 * }} SettingsDrawerElement
 */

class MemoryGallery {
  /**
   * @param {{ container: HTMLElement }} config
   */
  constructor({ container }) {
    this.container = container;

    // State
    /** @type {any[]} */
    this.files = [];
    /** @type {any} */
    this.selectedFile = null;
    this.currentView = 'gallery';
    this.editDirty = false;
    this.loaded = false;
    // The gallery's lives: reset() retires this one, and a listing that lands
    // under a retired life is dropped.
    this.lives = createLatestRequest();
    this.life = this.lives.begin();
    this.searchQuery = '';
    // Set from the list response; gauges are drawn only after it arrives.
    /** @type {number} */
    this.lineLimit = 0;
    /** @type {number} */
    this.lineWarning = 0;

    // DOM refs (populated by _buildDOM)
    this.loadingEl = null;
    this.errorEl = null;
    this.galleryView = null;
    this.detailView = null;
    /** @type {HTMLInputElement|null} */
    this.searchInput = null;
    this.summaryEl = null;
    this.fileListEl = null;
    this.detailHeaderEl = null;
    this.detailContentEl = null;
    this.detailActionsEl = null;

    this._buildDOM();
  }

  // ---- DOM Construction ---- //

  _buildDOM() {
    this.container.innerHTML = '';

    // Loading
    this.loadingEl = _el('div', 'memory-loading');
    renderState(this.loadingEl, { loading: true, message: 'Loading memory files' });
    this.loadingEl.style.display = 'none';
    this.container.appendChild(this.loadingEl);

    // Error
    this.errorEl = _el('div', 'memory-error');
    this.errorEl.style.display = 'none';
    this.container.appendChild(this.errorEl);

    // Gallery view
    this.galleryView = _el('div', 'memory-gallery-view');

    // Search bar
    const searchBar = _el('div', 'memory-search-bar');

    this.searchInput = document.createElement('input');
    this.searchInput.type = 'text';
    this.searchInput.className = 'memory-search-input';
    this.searchInput.placeholder = 'Search memory files...';
    this.searchInput.spellcheck = false;
    searchBar.appendChild(this.searchInput);

    const newBtn = document.createElement('button');
    newBtn.className = 'memory-new-btn';
    newBtn.textContent = '+ New';
    newBtn.title = 'Create new memory file';
    newBtn.addEventListener('click', () => this.promptCreateFile());
    searchBar.appendChild(newBtn);

    this.galleryView.appendChild(searchBar);

    // Summary strip
    this.summaryEl = _el('div', 'memory-summary');
    this.galleryView.appendChild(this.summaryEl);

    // File list
    this.fileListEl = _el('div', 'memory-file-list');
    this.galleryView.appendChild(this.fileListEl);

    this.container.appendChild(this.galleryView);

    // Detail view
    this.detailView = _el('div', 'memory-detail-view');
    this.detailView.style.display = 'none';

    this.detailHeaderEl = _el('div', 'memory-detail-header');
    this.detailActionsEl = _el('div', 'memory-detail-actions');
    this.detailContentEl = _el('div', 'memory-detail-content');

    this.detailView.appendChild(this.detailHeaderEl);
    this.detailView.appendChild(this.detailActionsEl);
    this.detailView.appendChild(this.detailContentEl);

    this.container.appendChild(this.detailView);
  }

  // ---- Data Loading ---- //

  async load() {
    const mine = this.life;
    /** @type {HTMLElement} */ (this.loadingEl).style.display = 'flex';
    /** @type {HTMLElement} */ (this.errorEl).style.display = 'none';
    // The first listing has nothing to search yet: the loading state stands
    // alone, and the search bar does not jump up when it goes.
    const first = !this.loaded && this.currentView !== 'detail';
    if (first && this.galleryView) this.galleryView.style.display = 'none';

    try {
      const data = await fetchMemoryFilesShared();
      // A reset while the listing was in flight discarded it: the next
      // activation lists afresh.
      if (!mine.isCurrent()) {
        /** @type {HTMLElement} */ (this.loadingEl).style.display = 'none';
        return;
      }
      this.files = data.files || [];
      this.lineLimit = data.line_limit;
      this.lineWarning = data.line_warning;
      /** @type {HTMLElement} */ (this.loadingEl).style.display = 'none';
      this.renderGallery();
      this.loaded = true;
    } catch (e) {
      /** @type {HTMLElement} */ (this.loadingEl).style.display = 'none';
      if (!mine.isCurrent()) return;
      if (first && this.galleryView) this.galleryView.style.display = '';
      /** @type {HTMLElement} */ (this.errorEl).style.display = 'flex';
      /** @type {HTMLElement} */ (this.errorEl).textContent =
        `Failed to load memory files: ${/** @type {Error} */ (e).message}`;
    }
  }

  // ---- Gallery View ---- //

  renderGallery() {
    if (this.galleryView) this.galleryView.style.display = '';
    if (this.detailView) this.detailView.style.display = 'none';
    this.currentView = 'gallery';

    this.bindSearch();
    this.renderSummary();
    this.renderFileList();
  }

  bindSearch() {
    if (!this.searchInput) return;

    const clone = /** @type {HTMLInputElement} */ (this.searchInput.cloneNode(true));
    this.searchInput.parentNode?.replaceChild(clone, this.searchInput);
    this.searchInput = clone;
    clone.value = this.searchQuery;

    const debouncedRender = debounce(() => {
      this.searchQuery = clone.value.trim();
      this.renderFileList();
    }, 150);

    clone.addEventListener('input', debouncedRender);
  }

  renderSummary() {
    if (!this.summaryEl) return;
    const total = this.files.length;
    const primary = this.files.find((f) => f.is_primary);
    const topicCount = total - (primary ? 1 : 0);
    this.summaryEl.textContent =
      `${total} file${total !== 1 ? 's' : ''} \u00B7 ` +
      `${primary ? '1 primary' : 'no primary'} \u00B7 ` +
      `${topicCount} topic`;
  }

  renderFileList() {
    if (!this.fileListEl) return;
    this.fileListEl.innerHTML = '';

    const filtered = this.getFilteredFiles();

    if (filtered.length === 0) {
      const empty = _el('div', 'memory-empty');
      empty.textContent =
        this.files.length === 0
          ? 'No memory files yet. Click "+ New" to create one.'
          : 'No matching files.';
      this.fileListEl.appendChild(empty);
      return;
    }

    // Primary file first, then alphabetical
    const sorted = [...filtered].sort((a, b) => {
      if (a.is_primary && !b.is_primary) return -1;
      if (!a.is_primary && b.is_primary) return 1;
      return a.filename.localeCompare(b.filename);
    });

    for (const file of sorted) {
      this.fileListEl.appendChild(this.renderFileCard(file));
    }
  }

  /** @param {any} file */
  renderFileCard(file) {
    const card = _el('div', 'memory-file-card');
    if (file.is_primary) card.classList.add('memory-file-primary');

    // Icon
    const icon = _el('div', 'memory-file-icon');
    icon.textContent = file.is_primary ? '\u25C8' : '\u25C7'; // ◈ filled diamond / ◇ open diamond
    if (file.is_primary) icon.classList.add('memory-icon-primary');
    card.appendChild(icon);

    // Body
    const body = _el('div', 'memory-file-body');

    const nameRow = _el('div', 'memory-file-name');
    nameRow.textContent = file.filename;
    body.appendChild(nameRow);

    const metaRow = _el('div', 'memory-file-meta');
    metaRow.textContent = `${file.line_count} lines \u00B7 ${formatBytes(file.size)}`;
    body.appendChild(metaRow);

    card.appendChild(body);

    // Line gauge (for primary file)
    if (file.is_primary) {
      const gauge = this.renderLineGauge(file.line_count);
      card.appendChild(gauge);
    }

    // Badge
    card.appendChild(this.renderBadge(file.is_primary));

    card.addEventListener('click', () => this.openDetail(file));
    return card;
  }

  /**
   * Build the PRIMARY/TOPIC badge shared by the file card and detail header.
   * @param {boolean} isPrimary
   * @returns {HTMLElement}
   */
  renderBadge(isPrimary) {
    const badge = _el('span', 'memory-file-badge');
    badge.classList.add(isPrimary ? 'memory-badge-primary' : 'memory-badge-topic');
    badge.textContent = isPrimary ? 'PRIMARY' : 'TOPIC';
    return badge;
  }

  /** @param {number} lineCount */
  renderLineGauge(lineCount) {
    const gauge = _el('div', 'memory-line-gauge');
    const fill = _el('div', 'memory-line-gauge-fill');
    const pct = Math.min(100, (lineCount / this.lineLimit) * 100);
    fill.style.width = pct + '%';

    if (lineCount >= this.lineLimit) {
      fill.classList.add('memory-gauge-over');
    } else if (lineCount >= this.lineWarning) {
      fill.classList.add('memory-gauge-warn');
    }

    gauge.appendChild(fill);
    gauge.title = `${lineCount}/${this.lineLimit} lines (truncated after ${this.lineLimit})`;
    return gauge;
  }

  getFilteredFiles() {
    if (!this.searchQuery) return this.files;
    const q = this.searchQuery.toLowerCase();
    return this.files.filter((f) => f.filename.toLowerCase().includes(q));
  }

  // ---- Detail View ---- //

  /** @param {any} file */
  async openDetail(file) {
    this.selectedFile = file;
    this.currentView = 'detail';
    this.editDirty = false;

    if (this.galleryView) this.galleryView.style.display = 'none';
    if (this.detailView) this.detailView.style.display = '';

    this.renderDetailHeader();
    this.renderDetailActions();
    await this.renderDetailContent();
  }

  renderDetailHeader() {
    if (!this.detailHeaderEl || !this.selectedFile) return;
    this.detailHeaderEl.innerHTML = '';

    const backBtn = document.createElement('button');
    backBtn.className = 'memory-back-btn';
    backBtn.textContent = '\u2190 Back';
    backBtn.addEventListener('click', () => this.closeDetail());
    this.detailHeaderEl.appendChild(backBtn);

    const nameEl = _el('span', 'memory-detail-name');
    nameEl.textContent = this.selectedFile.filename;
    this.detailHeaderEl.appendChild(nameEl);

    const spacer = _el('span', '');
    spacer.style.flex = '1';
    this.detailHeaderEl.appendChild(spacer);

    this.detailHeaderEl.appendChild(this.renderBadge(this.selectedFile.is_primary));
  }

  renderDetailActions() {
    if (!this.detailActionsEl) return;
    this.detailActionsEl.innerHTML = '';

    // Left: line gauge for primary
    const left = _el('div', 'memory-actions-left');
    if (this.selectedFile && this.selectedFile.is_primary) {
      const gauge = this.renderLineGauge(this.selectedFile.line_count);
      gauge.style.width = '120px';
      left.appendChild(gauge);

      const label = _el('span', 'memory-gauge-label');
      label.textContent = `${this.selectedFile.line_count}/${this.lineLimit}`;
      left.appendChild(label);
    }
    this.detailActionsEl.appendChild(left);

    // Right: action buttons
    const right = _el('div', 'memory-actions-right');

    if (!this.selectedFile?.is_primary) {
      const deleteBtn = document.createElement('button');
      deleteBtn.className = 'memory-delete-btn';
      deleteBtn.textContent = 'Delete';
      deleteBtn.addEventListener('click', () => this.deleteCurrentFile());
      right.appendChild(deleteBtn);
    }

    const discardBtn = document.createElement('button');
    discardBtn.className = 'memory-discard-btn';
    discardBtn.textContent = 'Discard';
    discardBtn.disabled = !this.editDirty;
    discardBtn.addEventListener('click', () => this.discardEdits());
    right.appendChild(discardBtn);

    const saveBtn = document.createElement('button');
    saveBtn.className = 'memory-save-btn';
    saveBtn.textContent = 'Save';
    saveBtn.disabled = !this.editDirty;
    saveBtn.addEventListener('click', () => this.saveFile());
    right.appendChild(saveBtn);

    this.detailActionsEl.appendChild(right);
  }

  async renderDetailContent() {
    if (!this.detailContentEl || !this.selectedFile) return;
    renderState(this.detailContentEl, { loading: true, message: 'Loading the file' });

    try {
      const data = await fetchJSON(
        `/api/claude-memory/${encodeURIComponent(this.selectedFile.filename)}`
      ); // fetchJSON prefixes internally
      this.detailContentEl.innerHTML = '';

      const textarea = document.createElement('textarea');
      textarea.className = 'memory-edit-textarea';
      textarea.spellcheck = false;
      textarea.value = data.content || '';

      textarea.addEventListener('input', () => {
        this.editDirty = true;
        this.renderDetailActions();

        // Update line gauge live
        const content = textarea.value;
        const lines = content.split('\n').length;
        this.selectedFile = { ...this.selectedFile, line_count: lines };
      });

      this.detailContentEl.appendChild(textarea);
    } catch (e) {
      this.detailContentEl.innerHTML = `<div class="memory-content-error">Error: ${escapeHtml(/** @type {Error} */ (e).message)}</div>`;
    }
  }

  // ---- Actions ---- //

  /**
   * Show a transient error in the banner, then auto-hide it. Shared by the
   * save/delete/create handlers (load() shows a persistent error instead).
   * @param {string} message
   */
  flashError(message) {
    const el = /** @type {HTMLElement} */ (this.errorEl);
    el.style.display = 'flex';
    el.textContent = message;
    setTimeout(() => {
      el.style.display = 'none';
    }, 4000);
  }

  async saveFile() {
    if (!this.selectedFile) return;
    const textarea = /** @type {HTMLTextAreaElement|null} */ (
      this.detailContentEl?.querySelector('.memory-edit-textarea')
    );
    if (!textarea) return;

    try {
      const updated = await apiRequest(
        `/api/claude-memory/${encodeURIComponent(this.selectedFile.filename)}`,
        {
          method: 'PUT',
          json: { content: textarea.value },
          errorPrefix: 'Save failed',
        }
      );
      this.editDirty = false;

      // Update the file in the list
      this.selectedFile = { ...this.selectedFile, ...updated };
      const idx = this.files.findIndex((f) => f.filename === this.selectedFile.filename);
      if (idx >= 0) this.files[idx] = this.selectedFile;

      this.renderDetailActions();
      this.renderDetailHeader();
    } catch (e) {
      this.flashError(/** @type {Error} */ (e).message);
    }
  }

  discardEdits() {
    this.editDirty = false;
    this.renderDetailContent();
    this.renderDetailActions();
  }

  async deleteCurrentFile() {
    if (!this.selectedFile) return;
    if (!confirm(`Delete "${this.selectedFile.filename}"? This cannot be undone.`)) return;

    try {
      await apiRequest(`/api/claude-memory/${encodeURIComponent(this.selectedFile.filename)}`, {
        method: 'DELETE',
        errorPrefix: 'Delete failed',
      });

      this.files = this.files.filter((f) => f.filename !== this.selectedFile.filename);
      this.selectedFile = null;
      this.editDirty = false;
      this.renderGallery();
    } catch (e) {
      this.flashError(/** @type {Error} */ (e).message);
    }
  }

  async promptCreateFile() {
    const filename = prompt('New memory file name (must end with .md):', 'new-topic.md');
    if (!filename) return;

    // Basic client-side validation
    if (!filename.endsWith('.md')) {
      alert('Filename must end with .md');
      return;
    }

    try {
      const newFile = await apiRequest('/api/claude-memory', {
        method: 'POST',
        json: { filename, content: `# ${filename.replace('.md', '')}\n\n` },
        errorPrefix: 'Create failed',
      });
      this.files.push(newFile);
      this.renderSummary();
      this.openDetail(newFile);
    } catch (e) {
      this.flashError(/** @type {Error} */ (e).message);
    }
  }

  // ---- Close Detail ---- //

  closeDetail() {
    if (this.editDirty) {
      if (!confirm('You have unsaved changes. Discard them?')) return;
    }

    this.currentView = 'gallery';
    this.selectedFile = null;
    this.editDirty = false;

    if (this.galleryView) this.galleryView.style.display = '';
    if (this.detailView) this.detailView.style.display = 'none';

    this.renderGallery();
  }

  // ---- State Reset ---- //

  reset() {
    this.life = this.lives.begin();
    this.files = [];
    this.selectedFile = null;
    this.currentView = 'gallery';
    this.editDirty = false;
    this.loaded = false;
    this.searchQuery = '';
  }
}

// ---- Public Export ---- //

/** The gallery the Notes detail shows now; a later mount retires it. */
/** @type {MemoryGallery|null} */
let _mounted = null;

/** Drawers whose close and unsaved-changes guard already serve `_mounted`. */
/** @type {WeakSet<HTMLElement>} */
const _boundDrawers = new WeakSet();

/**
 * Build the notes view into `container` and list the notes. Each call
 * replaces the previously mounted gallery. The settings drawer around it
 * (or `#settings-drawer`) is bound once: closing it retires the gallery and
 * drops the cached listing, and an unsaved edit asks before the drawer closes.
 * @param {HTMLElement} container
 * @returns {MemoryGallery}
 */
export function mountMemoryGallery(container) {
  if (_mounted) _mounted.reset();
  const gallery = new MemoryGallery({ container });
  _mounted = gallery;

  const drawer = /** @type {SettingsDrawerElement|null} */ (
    container.closest('#settings-drawer') ?? document.getElementById('settings-drawer')
  );
  if (drawer && !_boundDrawers.has(drawer)) {
    _boundDrawers.add(drawer);
    drawer.addEventListener('drawer:close', () => {
      _mounted?.reset();
      _mounted = null;
      resetFetchCache();
    });
    drawer.registerUnsavedGuard?.(() => {
      if (!_mounted?.editDirty) return true;
      return confirm('You have unsaved memory changes. Discard them?');
    });
  }

  gallery.load();
  return gallery;
}

export function initMemoryGallery() {
  const drawer = /** @type {SettingsDrawerElement|null} */ (
    document.getElementById('settings-drawer')
  );
  if (!drawer) return;

  const memoryPanel = document.getElementById('tab-memory');
  if (!memoryPanel) return;

  // Section container, so the panel can also hold the static subtitle
  // index.html renders above it (the gallery clears its own container on
  // build). Falls back to the panel itself for fixtures mounting a bare
  // `#tab-memory`, matching the scaffold galleries.
  const memoryContainer = document.getElementById('memory-gallery-section') || memoryPanel;
  const memoryGallery = new MemoryGallery({ container: memoryContainer });

  // Load when tab becomes active
  memoryPanel.addEventListener('drawer:tab-activate', () => {
    if (!memoryGallery.loaded) memoryGallery.load();
  });

  // Reset on drawer close (B2)
  drawer.addEventListener('drawer:close', () => {
    memoryGallery.reset();
    resetFetchCache();
  });

  // Register unsaved-changes guard (uses composite array via B1 fix)
  drawer.registerUnsavedGuard(() => {
    if (!memoryGallery.editDirty) return true;
    return confirm('You have unsaved memory changes. Discard them?');
  });
}
