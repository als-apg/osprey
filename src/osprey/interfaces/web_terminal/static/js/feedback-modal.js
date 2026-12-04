/**
 * Centered, `aria-modal` dialog shell for the feedback flow.
 *
 * This module owns the overlay — scrim, panel, focus, Escape, and the
 * document lifecycle — and the feedback form inside it (feedback text, channel
 * radios, attachment checkboxes, action row). What the form's actions DO is
 * the caller's: every action hands the form state to a callback.
 *
 * Three deliberate departures from `palette.js`, whose overlay lifecycle this
 * otherwise follows:
 *
 * 1. **The node is created on open and removed on close, never parked.** The
 *    palette keeps one hidden overlay between opens; a feedback overlay must
 *    not, because `osprey-drawer.js`'s `_syncBackgroundInert()` marks every
 *    top-level `<body>` child `inert` + `aria-hidden` when a drawer opens, and
 *    a parked overlay would be caught by that pass and come back unusable.
 * 2. **Removal is synchronous**, for the same reason: a transition-delayed
 *    removal leaves a parked node in the document for the length of the fade.
 *    The open animation is kept; the close is instant.
 * 3. **A real focus trap.** The palette traps Tab by swallowing it, which is
 *    sound only because its overlay has exactly one focusable node. This
 *    dialog has several, so it installs the shared trap from
 *    `/design-system/js/focus-trap.js`.
 *
 * Escape is handled on a CAPTURE-phase `document` listener that stops
 * propagation, which places it ahead of the drawer's bubble-phase Escape — the
 * modal closes and the drawer beneath it stays open. The one exception is the
 * command palette: it registers its own capture-phase Escape when it opens, so
 * while it is open this handler bails without consuming anything and lets the
 * palette close itself first.
 *
 * @module feedback-modal
 */

import { el } from '/design-system/js/dom.js';
import {
  focusableElements,
  installFocusTrap,
  removeFocusTrap,
} from '/design-system/js/focus-trap.js';

import { onRequestFiled } from './feedback-client.js';
import { isOpen as isPaletteOpen } from './palette.js';
import { onRequestsChange, openRequests, requestsAvailable } from './requests-boot.js';

// ---- Module state ----

const DEFAULT_TITLE = 'Send feedback';

/** Hint shown beside the session-context checkbox when there is no session. */
export const NO_SESSION_HINT = 'no session yet';

/**
 * The two-step statement shown between the checkboxes and the action button on
 * the tracker and Email channels while session context is ticked. It states, in
 * order and before the click, exactly what the action button will do — the
 * context cannot ride a prefilled URL, so the report travels by clipboard and
 * the draft opens with a line marking where to paste it. Deliberately plain:
 * nothing here is irreversible, so nothing here needs a warning tone.
 */
export const PASTE_STEP_COPY = 'Your full report is copied to your clipboard.';

/** Step two of {@link PASTE_STEP_COPY}, per outbound channel kind. */
export const PASTE_STEP_OPEN = Object.freeze({
  github: 'A GitHub issue draft opens — paste the report into the issue body.',
  gitlab: 'A GitLab issue draft opens — paste the report into the issue body.',
  email: 'An email draft opens — paste the report into the message body.',
});

/**
 * The artifact-inventory time-window sentence. The server-side composer states
 * the same rule in its own block header (`feedback_composer.NEARBY_ARTIFACTS_HEADER`);
 * the two surfaces are worded independently and neither imports the other.
 * The window's artifacts are ones no session owns, so the sentence must not
 * let them read as this session's.
 */
const ARTIFACT_WINDOW_DISCLOSURE =
  'plus artifacts no session owns from the same time window, which are not ' +
  'this session’s and may include work from the chat panel or a CLI conversation';

/**
 * What the `(?)` popover discloses, one paragraph per entry.
 *
 * Exported so the wording is pinned by a test rather than living only in the
 * markup: it is a privacy disclosure, and a user deciding whether to attach a
 * session to a public issue is entitled to have it describe what is actually
 * attached.
 *
 * The metadata paragraph names **only** what the checkbox governs. Identity and
 * the timestamp travel whether it is ticked or not (`routes/feedback.py`'s
 * `_metadata` puts `submitted` and `user` above the `include_metadata` branch),
 * so listing either of them as something the checkbox adds would tell a sender
 * they can withhold what they cannot — and would contradict the first paragraph
 * two lines above it.
 *
 * @type {readonly string[]}
 */
export const FEEDBACK_DISCLOSURE_PARAGRAPHS = Object.freeze([
  'Always sent: the feedback text you type, a timestamp, and your username ' +
    'when the deployment knows it.',
  'Deployment metadata (on by default): the OSPREY version, which preset this ' +
    'deployment was built from, its channel-finder mode, the application name, ' +
    'and your browser.',
  'Session context (off by default): this session’s id, its tool-call and ' +
    'agent event log, its chat history, and the terminal scrollback. It is ' +
    'triaged newest-first and truncated to fit a size budget, so a long ' +
    'session is attached in part rather than in full. On the issue-tracker ' +
    'and Email channels it travels by paste: sending copies your full report ' +
    'to your clipboard, and the draft opens with one line saying to paste ' +
    'it there.',
  'The artifact inventory lists titles and ids only — the artifacts this ' +
    `session owns, ${ARTIFACT_WINDOW_DISCLOSURE}.`,
  'Nothing leaves this page until you click an action button.',
  'Whichever channel you choose, every submission is also recorded on this ' + 'deployment.',
]);

/**
 * Who reads a submission, shown when Requests are available
 * (`requestsAvailable()`): a send is then a Problem request that the
 * deployment's receivers read, attached session context included. Without
 * Requests the form shows no such line.
 */
export const READERS_LINE =
  'The people who run this deployment read this text and the session context you attach.';

/** The pointer shown after a send that filed a Problem request. */
export const REQUEST_POINTER_TEXT = 'Filed as a Problem request.';

/** The pointer's button: opens the Requests dialog on the filed request. */
export const REQUEST_POINTER_ACTION = 'Open in Requests';

/** Per-channel-kind caveat shown under the channel picker. */
const CHANNEL_HINTS = Object.freeze({
  local: '',
  github: 'Requires a GitHub account',
  gitlab: 'Requires a GitLab account',
  email: 'If nothing opens, use Local instead',
});

/** Label of the channel kind's "open the outside thing" button. */
const CHANNEL_ACTION_LABELS = Object.freeze({
  local: '',
  github: 'Open GitHub issue',
  gitlab: 'Open GitLab issue',
  email: 'Open email draft',
});

/** Radio value of the Local channel. */
const LOCAL = 'local';

/** Radio value of the Email channel. */
const EMAIL = 'email';

// Every currently open modal. A Set rather than a boolean so `open()`/`close()`
// stay idempotent per instance and `isFeedbackModalOpen()` cannot be desynced
// by a second instance.
/** @type {Set<FeedbackModal>} */
const _openModals = new Set();

/**
 * @typedef {'local'|'github'|'gitlab'|'email'} FeedbackChannel
 */

/**
 * One of the deployment's configured issue trackers (`web.feedback.trackers`
 * plus the `github_repo` sugar), already normalised by the caller. Each
 * renders as one radio between Local and Email, captioned by `label`.
 *
 * @typedef {object} FeedbackTracker
 * @property {string} id - unique among the list; the radio's value.
 * @property {'github'|'gitlab'} kind - picks the wording and the URL builder.
 * @property {string} label - the radio caption, facility-authored.
 * @property {string} target - `owner/name` (GitHub) or the project URL (GitLab).
 */

/**
 * @typedef {object} FeedbackFormState
 * @property {string} text - the typed feedback.
 * @property {FeedbackChannel} channel - the selected delivery channel; a
 *   tracker reports its kind.
 * @property {FeedbackTracker|null} tracker - the selected tracker, on the
 *   tracker channels; null on Local and Email.
 * @property {boolean} metadataOn - attach deployment metadata (default true).
 * @property {boolean} contextOn - attach session context (default false;
 *   reported false whenever there is no session to attach).
 * @property {string|null} sessionId - the session the context would come from.
 */

/**
 * @typedef {object} FeedbackModalOptions
 * @property {() => string|null} [getSessionId] - the current terminal session
 *   id. Injected rather than imported from `terminal.js` so the dialog has no
 *   dependency on the terminal module. Defaults to "no session".
 * @property {(state: FeedbackFormState) => void} [onSubmit] - the `submit`
 *   event: the Local channel's Send button.
 * @property {(state: FeedbackFormState) => void} [onCopy] - the `copy` event:
 *   the inline copy button on the session-context row.
 * @property {(state: FeedbackFormState) => void} [onOpenChannel] - the `open`
 *   event: "Open GitHub issue" / "Open GitLab issue" / "Open email draft".
 * @property {() => void} [onClose] - called once per close, after teardown.
 */

// ---- Public API ----

/**
 * Whether a feedback modal is currently open.
 *
 * Exported for keyboard arbitration: `palette-boot.js` owns Cmd/Ctrl+K on a
 * capture-phase listener registered at boot, so it always runs before a
 * listener this module adds at open time and cannot be pre-empted by ordering.
 * It has to consult this instead.
 *
 * @returns {boolean}
 */
export function isFeedbackModalOpen() {
  return _openModals.size > 0;
}

/**
 * A body-appended modal dialog with a scrim, a focus trap and an Escape close.
 *
 * One instance can be opened and closed repeatedly; each open builds a fresh
 * node tree and each close removes it from the document.
 */
export class FeedbackModal {
  /**
   * @param {FeedbackModalOptions} [options]
   */
  constructor(options = {}) {
    /** @type {FeedbackModalOptions} */
    this._options = options;
    this._opened = false;
    /** @type {HTMLElement|null} */
    this._overlayEl = null;
    /** @type {HTMLElement|null} */
    this._dialogEl = null;
    /** @type {HTMLElement|null} */
    this._bodyEl = null;
    /** @type {HTMLElement|null} */
    this._previousFocus = null;
    /** @param {KeyboardEvent} event */
    this._onKeydown = (event) => this._handleKeydown(event);

    // The draft. It lives on the instance, not in the DOM, so it survives both
    // a channel switch (which re-renders the action row) and a close/reopen —
    // an accidental Escape must not throw away a half-written report.
    this._text = '';
    /** @type {FeedbackTracker[]} */
    this._trackers = [];
    // The checked radio's value: `local`, `email`, or a tracker's id. The
    // channel and tracker the form reports are derived from it on demand, so
    // a tracker list that changes underneath cannot leave a stale pair.
    /** @type {string} */
    this._selection = LOCAL;
    this._metadataOn = true;
    this._contextOn = false;

    /** @type {HTMLTextAreaElement|null} */
    this._textEl = null;
    /** @type {HTMLInputElement|null} */
    this._contextCheckEl = null;
    /** @type {HTMLElement|null} */
    this._contextHintEl = null;
    /** @type {HTMLButtonElement|null} */
    this._contextCopyEl = null;
    /** @type {HTMLElement|null} */
    this._channelHintEl = null;
    /** @type {HTMLElement|null} */
    this._channelGroupEl = null;
    /** @type {HTMLElement|null} */
    this._stepsEl = null;
    /** @type {HTMLElement|null} */
    this._actionsEl = null;
    // Per-open: `_readersEl` (the readers line) and `_pointerEl` (the pointer
    // to a filed Problem request) are set while open and nulled on close;
    // `_unsubscribe` holds the open dialog's Requests and filing listeners.
  }

  /**
   * The current form state — the payload every action event carries.
   *
   * `contextOn` is reported false whenever there is no session, so a caller
   * can never be handed "attach the context" together with a null session id.
   *
   * @returns {FeedbackFormState}
   */
  formState() {
    const sessionId = this._sessionId();
    const tracker = this._selectedTracker();
    return {
      text: this._text,
      channel: this._channelKind(),
      tracker,
      metadataOn: this._metadataOn,
      contextOn: this._contextOn && sessionId !== null,
      sessionId,
    };
  }

  /**
   * Replace the offered issue trackers.
   *
   * Applied in place while the dialog is open — the radios are rebuilt and
   * the dependent controls re-derived. A selected tracker that the new list
   * no longer carries falls back to Local rather than lingering as a radio
   * that no longer exists.
   *
   * @param {FeedbackTracker[]} trackers
   * @returns {void}
   */
  setTrackers(trackers) {
    this._trackers = trackers.map((tracker) => ({ ...tracker }));
    if (
      this._selectedTracker() === null &&
      this._selection !== LOCAL &&
      this._selection !== EMAIL
    ) {
      this._selection = LOCAL;
    }
    if (this._channelGroupEl) {
      this._renderChannelRadios(this._channelGroupEl);
      this._syncControls();
    }
  }

  /**
   * Whether this modal is currently open.
   *
   * @returns {boolean}
   */
  isOpen() {
    return this._opened;
  }

  /**
   * The dialog's content slot — the element the feedback form is built into,
   * and where the caller's notice line and manual-copy fallback go.
   *
   * Null while the modal is closed: the node tree does not outlive an open.
   *
   * @returns {HTMLElement|null}
   */
  get bodyElement() {
    return this._bodyEl;
  }

  /**
   * Build the overlay, attach it to `<body>` and move focus inside.
   *
   * Idempotent — reopening an open modal only re-focuses it.
   *
   * @returns {void}
   */
  open() {
    if (this._opened) {
      this._moveFocusIn();
      return;
    }
    this._previousFocus =
      document.activeElement instanceof HTMLElement ? document.activeElement : null;
    this._opened = true;
    _openModals.add(this);

    const overlay = this._build();
    document.body.appendChild(overlay);
    this._unsubscribe = [
      onRequestsChange(() => this._syncReaders()),
      onRequestFiled((requestId) => this._showRequestPointer(requestId)),
    ];
    installFocusTrap(this._dialogEl ?? overlay);
    document.addEventListener('keydown', this._onKeydown, true);

    // The reveal and the focus have to land in the same frame: focusing an
    // element inside a `visibility: hidden` subtree is a spec'd no-op, and the
    // stylesheet keeps the overlay hidden until `.visible` is on it. The
    // staleness guard covers an open/close pair inside one frame.
    requestAnimationFrame(() => {
      if (!this._opened) return;
      overlay.classList.add('visible');
      this._moveFocusIn();
    });
  }

  /**
   * Remove the overlay from the document and restore focus.
   *
   * Idempotent — a no-op when already closed, so every dismissal path (close
   * button, scrim, Escape, caller) can call it unconditionally.
   *
   * @returns {void}
   */
  close() {
    if (!this._opened) return;
    this._opened = false;
    _openModals.delete(this);
    document.removeEventListener('keydown', this._onKeydown, true);
    for (const stop of this._unsubscribe ?? []) stop();

    if (this._dialogEl) removeFocusTrap(this._dialogEl);
    if (this._overlayEl) this._overlayEl.remove();
    this._overlayEl = null;
    this._dialogEl = null;
    this._bodyEl = null;
    this._textEl = null;
    this._contextCheckEl = null;
    this._contextHintEl = null;
    this._contextCopyEl = null;
    this._channelHintEl = null;
    this._channelGroupEl = null;
    this._stepsEl = null;
    this._actionsEl = this._readersEl = this._pointerEl = null;

    this._restoreFocus();
    if (this._options.onClose) this._options.onClose();
  }

  // ---- Internals ----

  /**
   * Build the scrim + dialog tree for one open.
   *
   * @returns {HTMLElement} the scrim, with the dialog already inside it
   */
  _build() {
    const overlay = el('div', 'feedback-modal-overlay');
    overlay.addEventListener('mousedown', (event) => {
      // Only a press on the scrim itself dismisses; a press that started
      // inside the dialog (a drag off a text selection, say) must not.
      if (event.target === overlay) this.close();
    });

    const dialog = el('div', 'feedback-modal-dialog');
    dialog.setAttribute('role', 'dialog');
    dialog.setAttribute('aria-modal', 'true');
    dialog.setAttribute('aria-label', DEFAULT_TITLE);
    dialog.tabIndex = -1;

    const header = el('div', 'feedback-modal-header');
    const heading = el('h2', 'feedback-modal-title');
    heading.textContent = DEFAULT_TITLE;
    header.appendChild(heading);

    const closeBtn = document.createElement('button');
    closeBtn.type = 'button';
    closeBtn.className = 'feedback-modal-close';
    closeBtn.setAttribute('aria-label', 'Close');
    closeBtn.textContent = '×';
    closeBtn.addEventListener('click', () => this.close());
    header.appendChild(closeBtn);

    const body = el('div', 'feedback-modal-body');
    this._buildForm(body);

    dialog.appendChild(header);
    dialog.appendChild(body);
    overlay.appendChild(dialog);

    this._overlayEl = overlay;
    this._dialogEl = dialog;
    this._bodyEl = body;
    return overlay;
  }

  /**
   * Build the feedback form into the body slot and wire it to the draft.
   *
   * Every control is rebuilt from `this._*` draft fields on each open, so the
   * DOM is a view of the state and never its owner.
   *
   * @param {HTMLElement} body
   * @returns {void}
   */
  _buildForm(body) {
    const textLabel = el('label', 'feedback-field-label');
    textLabel.textContent = 'What happened?';
    const text = document.createElement('textarea');
    text.className = 'feedback-text';
    text.rows = 6;
    text.value = this._text;
    text.placeholder = 'What you expected, what happened instead, and how to reach it.';
    text.addEventListener('input', () => {
      this._text = text.value;
    });
    textLabel.appendChild(text);
    this._textEl = text;
    body.appendChild(textLabel);

    body.appendChild(this._buildChannels());
    body.appendChild(this._buildAttachments());
    this._readersEl = body.appendChild(el('p', 'feedback-channel-hint feedback-readers'));
    body.appendChild(this._buildSteps());

    const actions = el('div', 'feedback-actions');
    this._actionsEl = actions;
    body.appendChild(actions);

    this._syncControls();
  }

  /**
   * The readers line, shown exactly while Requests are available (an empty,
   * hidden line otherwise, so the form reads as it does without Requests).
   * Re-run on every availability change while the dialog is open.
   *
   * @returns {void}
   */
  _syncReaders() {
    if (!this._readersEl) return;
    this._readersEl.textContent = requestsAvailable() ? READERS_LINE : '';
    this._readersEl.toggleAttribute('hidden', !requestsAvailable());
  }

  /**
   * After a send that filed a Problem request: one line naming it, with a
   * button that makes way for the Requests dialog opened on that request.
   * The feedback dialog closes first — two stacked focus traps would fight —
   * and synchronously, so the click's activation reaches the Requests dialog.
   *
   * @param {string} requestId
   * @returns {void}
   */
  _showRequestPointer(requestId) {
    const line = el('p', 'feedback-channel-hint feedback-request-pointer');
    const open = this._actionButton('feedback-request-open', REQUEST_POINTER_ACTION, () => {
      this.close();
      openRequests({ select: requestId });
    });
    line.append(`${REQUEST_POINTER_TEXT} `, open);
    this._pointerEl = this._bodyEl?.appendChild(line) ?? null;
  }

  /**
   * The two-step statement for the outbound channels. Built once per open and
   * kept hidden until `_syncControls` decides it applies: an outbound channel
   * with the context box ticked, i.e. exactly the sends that end in a paste.
   *
   * @returns {HTMLElement}
   */
  _buildSteps() {
    const panel = el('div', 'feedback-paste-steps');
    panel.toggleAttribute('hidden', true);
    const list = document.createElement('ol');
    panel.appendChild(list);
    this._stepsEl = panel;
    return panel;
  }

  /**
   * The delivery-channel radio group and its per-channel hint line.
   *
   * @returns {HTMLElement}
   */
  _buildChannels() {
    const group = el('div', 'feedback-channels');
    group.setAttribute('role', 'radiogroup');
    group.setAttribute('aria-label', 'Where to send this');
    this._channelGroupEl = group;
    this._renderChannelRadios(group);

    const hint = el('p', 'feedback-channel-hint');
    this._channelHintEl = hint;

    const section = el('div', 'feedback-channel-section');
    section.appendChild(group);
    section.appendChild(hint);
    return section;
  }

  /**
   * (Re)build the radios: Local, one per configured tracker in the order
   * given, Email. Idempotent over `group`, so {@link setTrackers} can call it
   * on an open dialog.
   *
   * @param {HTMLElement} group
   * @returns {void}
   */
  _renderChannelRadios(group) {
    group.replaceChildren();
    /** @type {{value: string, label: string}[]} */
    const rows = [
      { value: LOCAL, label: 'Local' },
      ...this._trackers.map((tracker) => ({ value: tracker.id, label: tracker.label })),
      { value: EMAIL, label: 'Email' },
    ];
    for (const { value, label } of rows) {
      const wrap = el('label', 'feedback-channel-option');
      const radio = document.createElement('input');
      radio.type = 'radio';
      radio.name = 'feedback-channel';
      radio.value = value;
      radio.checked = this._selection === value;
      radio.addEventListener('change', () => {
        if (!radio.checked) return;
        this._selection = value;
        this._syncControls();
      });
      const caption = el('span', 'feedback-channel-label');
      caption.textContent = label;
      wrap.appendChild(radio);
      wrap.appendChild(caption);
      group.appendChild(wrap);
    }
  }

  /**
   * The tracker the checked radio stands for, or null on Local and Email —
   * and null for a tracker id the current list no longer carries.
   *
   * @returns {FeedbackTracker|null}
   */
  _selectedTracker() {
    return this._trackers.find((tracker) => tracker.id === this._selection) ?? null;
  }

  /**
   * The channel kind the checked radio stands for.
   *
   * @returns {FeedbackChannel}
   */
  _channelKind() {
    if (this._selection === EMAIL) return 'email';
    const tracker = this._selectedTracker();
    return tracker === null ? 'local' : tracker.kind;
  }

  /**
   * The two attachment checkboxes plus the `(?)` disclosure popover.
   *
   * @returns {HTMLElement}
   */
  _buildAttachments() {
    const section = el('div', 'feedback-attachments');

    const metadata = this._checkbox(
      'feedback-metadata-check',
      'Include deployment metadata',
      this._metadataOn,
      (checked) => {
        this._metadataOn = checked;
      }
    );
    section.appendChild(metadata.row);

    const context = this._checkbox(
      'feedback-context-check',
      'Include session context',
      this._contextOn,
      (checked) => {
        this._contextOn = checked;
        this._syncControls();
      }
    );
    this._contextCheckEl = context.input;
    const contextHint = el('span', 'feedback-context-hint');
    this._contextHintEl = contextHint;
    context.row.appendChild(contextHint);

    // The buttons sit BESIDE the label in a shared line, not inside it: a
    // click on an element inside a <label> can activate the labelled checkbox,
    // and whether "the target is interactive" exempts it is exactly the kind
    // of behaviour that varies by engine. Structure beats spec-trivia here.
    const line = el('div', 'feedback-check-line');
    line.appendChild(context.row);

    // The explicit copy affordance lives on the row it copies, not in the
    // action row: it is a utility beside the checkbox, never a step of
    // sending. It carries `feedback-action` so the in-flight lock in
    // feedback-boot.js covers it.
    const copy = document.createElement('button');
    copy.type = 'button';
    copy.className = 'feedback-action feedback-copy-context';
    copy.textContent = 'Copy';
    copy.setAttribute('aria-label', 'Copy session context to the clipboard');
    copy.addEventListener('click', () => {
      if (copy.disabled) return;
      this._emit(this._options.onCopy);
    });
    this._contextCopyEl = copy;
    line.appendChild(copy);

    const toggle = document.createElement('button');
    toggle.type = 'button';
    toggle.className = 'feedback-help-toggle';
    toggle.textContent = '(?)';
    toggle.setAttribute('aria-label', 'What gets sent');
    toggle.setAttribute('aria-expanded', 'false');
    line.appendChild(toggle);
    section.appendChild(line);

    const popover = el('div', 'feedback-help-popover');
    popover.setAttribute('role', 'note');
    popover.toggleAttribute('hidden', true);
    for (const paragraph of FEEDBACK_DISCLOSURE_PARAGRAPHS) {
      const p = document.createElement('p');
      p.textContent = paragraph;
      popover.appendChild(p);
    }
    toggle.addEventListener('click', () => {
      const open = toggle.getAttribute('aria-expanded') === 'true';
      toggle.setAttribute('aria-expanded', open ? 'false' : 'true');
      popover.toggleAttribute('hidden', open);
    });
    section.appendChild(popover);

    return section;
  }

  /**
   * One labelled checkbox row.
   *
   * @param {string} className
   * @param {string} label
   * @param {boolean} checked
   * @param {(checked: boolean) => void} onChange
   * @returns {{row: HTMLElement, input: HTMLInputElement}}
   */
  _checkbox(className, label, checked, onChange) {
    const row = el('label', 'feedback-check-row');
    const input = document.createElement('input');
    input.type = 'checkbox';
    input.className = className;
    input.checked = checked;
    input.addEventListener('change', () => onChange(input.checked));
    const caption = el('span', 'feedback-check-label');
    caption.textContent = label;
    row.appendChild(input);
    row.appendChild(caption);
    return { row, input };
  }

  /**
   * Re-derive everything that depends on the channel or on session
   * availability: the channel hint, the context checkbox and its copy button,
   * the readers line, the two-step statement, the action row.
   *
   * @returns {void}
   */
  _syncControls() {
    const sessionId = this._sessionId();
    const kind = this._channelKind();

    if (this._channelHintEl) this._channelHintEl.textContent = CHANNEL_HINTS[kind];
    this._syncReaders();

    if (this._contextCheckEl) {
      this._contextCheckEl.disabled = sessionId === null;
      this._contextCheckEl.checked = this._contextOn && sessionId !== null;
    }
    if (this._contextHintEl) {
      this._contextHintEl.textContent = sessionId === null ? NO_SESSION_HINT : '';
    }
    // The copy button follows the session, not the checkbox: it is an explicit
    // act of its own, and what it copies is the context bundle regardless of
    // what a send would attach.
    if (this._contextCopyEl) this._contextCopyEl.disabled = sessionId === null;

    this._syncSteps(sessionId, kind);
    this._renderActions(kind);
  }

  /**
   * Show the two-step statement exactly when it is true: an outbound channel,
   * the context box ticked, a session to read it from.
   *
   * @param {string|null} sessionId
   * @param {FeedbackChannel} channel
   * @returns {void}
   */
  _syncSteps(sessionId, channel) {
    const panel = this._stepsEl;
    if (!panel) return;
    const applies = channel !== 'local' && this._contextOn && sessionId !== null;
    panel.toggleAttribute('hidden', !applies);
    const list = panel.querySelector('ol');
    if (!list) return;
    list.replaceChildren();
    if (!applies) return;
    for (const step of [PASTE_STEP_COPY, PASTE_STEP_OPEN[channel]]) {
      const item = document.createElement('li');
      item.textContent = step;
      list.appendChild(item);
    }
  }

  /**
   * Rebuild the channel-dependent action row: one button per channel — Send
   * for Local, the "open the outside thing" button for the trackers and Email.
   *
   * @param {FeedbackChannel} channel
   * @returns {void}
   */
  _renderActions(channel) {
    const row = this._actionsEl;
    if (!row) return;
    row.replaceChildren();

    if (channel === 'local') {
      row.appendChild(
        this._actionButton('feedback-send primary', 'Send', () =>
          this._emit(this._options.onSubmit)
        )
      );
      return;
    }

    row.appendChild(
      this._actionButton('feedback-open-channel primary', CHANNEL_ACTION_LABELS[channel], () =>
        this._emit(this._options.onOpenChannel)
      )
    );
  }

  /**
   * One action-row button. The handler re-checks `disabled` because a
   * programmatic `click()` is not required to honor it.
   *
   * @param {string} className
   * @param {string} label
   * @param {() => void} onClick
   * @returns {HTMLButtonElement}
   */
  _actionButton(className, label, onClick) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = `feedback-action ${className}`;
    button.textContent = label;
    button.addEventListener('click', () => {
      if (button.disabled) return;
      onClick();
    });
    return button;
  }

  /**
   * Hand the current form state to one of the action callbacks.
   *
   * @param {((state: FeedbackFormState) => void)|undefined} handler
   * @returns {void}
   */
  _emit(handler) {
    // A new action makes the previous send's pointer stale.
    this._pointerEl?.remove();
    if (handler) handler(this.formState());
  }

  /**
   * The current session id, normalized to null.
   *
   * @returns {string|null}
   */
  _sessionId() {
    const getter = this._options.getSessionId;
    if (!getter) return null;
    return getter() ?? null;
  }

  /**
   * Capture-phase Escape handler. Owns nothing else.
   *
   * @param {KeyboardEvent} event
   * @returns {void}
   */
  _handleKeydown(event) {
    if (!this._opened) return;
    // The palette layers above this dialog and runs its own capture-phase
    // Escape. While it is open the key belongs to it, so consume nothing —
    // not even the default.
    if (isPaletteOpen()) return;
    if (event.key !== 'Escape') return;
    event.preventDefault();
    event.stopPropagation();
    this.close();
  }

  /**
   * Focus the first control in the content slot, falling back to the header's
   * close button and then to the dialog itself.
   *
   * The body is preferred over plain document order because the close button
   * comes first in the markup: opening a feedback dialog with the dismiss
   * control focused reads as "are you sure you want to leave", which is the
   * opposite of the intent.
   *
   * @returns {void}
   */
  _moveFocusIn() {
    const dialog = this._dialogEl;
    if (!dialog) return;
    const body = this._bodyEl;
    const [first] = body ? focusableElements(body) : [];
    const [fallback] = focusableElements(dialog);
    const target = first ?? fallback;
    if (target) target.focus();
    else dialog.focus();
  }

  /**
   * Return focus to whatever had it before the modal opened, if that element
   * is still in the document.
   *
   * @returns {void}
   */
  _restoreFocus() {
    const previous = this._previousFocus;
    this._previousFocus = null;
    if (previous && document.contains(previous)) previous.focus();
  }
}
