// @ts-check
/* OSPREY Web Terminal — Onboarding tour.
 *
 * An invite card (Take the tour / Skip) followed by spotlighted steps over
 * the LIVE shell: each step may drive the UI it points at (open the
 * control-target popover, show a panel) and undoes that action when the
 * tour moves on. Replaces the retired one-time rail hint.
 *
 * Honesty rule: the tour never promises safety properties. The target step
 * reads the control-target chip's own rendered words (the server-derived
 * facts) and states them as the CURRENT configuration — nothing more.
 * Approval flows are config-dependent and therefore never mentioned.
 *
 * What the agent can do here, the questions offered as chips, and the chip
 * row itself come from first-contact.js, which the chat's empty state renders too; that module's header carries the reasoning.
 *
 * Invite policy (`GET /api/panels` → `tour.policy`, resolved server-side
 * from `web.tour` / `OSPREY_WEB_TOUR`):
 *   once   — invite until this browser dismisses it ("Don't show this
 *            again", or completing the tour)
 *   always — invite on every load, no permanent dismissal (shared screens)
 *   never  — no automatic invite
 * ☰ More in the sidebar and the command palette start the tour on demand
 * regardless of policy. The dismissal flag is storage-scoped so users
 * sharing a browser on a multi-user deployment do not dismiss each other's
 * invite.
 *
 * All text is assembled with createElement/textContent — never innerHTML —
 * because two rendered values (the chip's target name and state) originate
 * in facility-configured free text.
 *
 * Steps whose anchor is absent or hidden on this page (panel not enabled) drop
 * out and the step count adjusts. The control-target
 * step also drops out when the deployment has no control target
 * (`<html data-control-target="off">`): the block then holds only the clock.
 * See `liveAnchor()`. Esc closes at any point; arrows/Enter navigate; focus
 * is trapped inside the card.
 */

import { installFocusTrap, removeFocusTrap } from '/design-system/js/focus-trap.js';
import { isMacPlatform, paletteChord } from '/design-system/js/platform.js';
import { scopedStorageKey } from '/design-system/js/storage-scope.js';
import { hintFor } from './key-bindings.js';
import { KIND_REAL, KIND_REHEARSAL, KIND_SIMULATOR, KIND_WORDS } from './control-target-facts.js';
import { capabilitySentence, chipRow, starterPrompts } from './first-contact.js';
import { createSpotlight } from './tour-spotlight.js';

/** Dismissal flag ("Don't show this again" / completed). Scoped per user. */
const DISMISS_BASE = 'osprey-tour-dismissed-v2';

/** Delay between boot and the automatic invite, so the shell settles. */
export const INVITE_DELAY_MS = 700;

/** How long activation (popover, panel) gets before the spotlight re-wraps. */
const SETTLE_MS = 160;

/* ---- Server-derived facts (applyTourConfig) ---- */

/**
 * What the tour reads off `GET /api/panels` for itself: when to invite.
 * Everything the cards SAY about this deployment belongs to first-contact.js,
 * which panel-manager.js hands the same payload.
 * @type {{policy: string}}
 */
let facts = { policy: 'never' };

/**
 * The label a panel's sidebar row is wearing, read off the row itself so the
 * card and the sidebar cannot disagree. `fallback` covers a row that renders
 * no label element.
 *
 * @param {string} panelId
 * @param {string} fallback
 * @returns {string}
 */
function panelLabel(panelId, fallback) {
  const label = panelRow(panelId)?.querySelector('.osprey-nav-label')?.textContent?.trim();
  return label || fallback;
}

/* ---- Storage ---- */

const dismissKey = () => scopedStorageKey(DISMISS_BASE);

const isDismissed = () => {
  try {
    return localStorage.getItem(dismissKey()) === '1';
  } catch {
    return false;
  }
};

/** @param {boolean} on */
const setDismissed = (on) => {
  try {
    if (on) localStorage.setItem(dismissKey(), '1');
    else localStorage.removeItem(dismissKey());
  } catch {
    /* storage unavailable — the invite just shows again next time */
  }
};

/* ---- DOM helpers (no innerHTML anywhere) ---- */

/**
 * Keyed on the tag literal so callers get the concrete element type back
 * (`el('button', …)` is an HTMLButtonElement, with `.type` and `.disabled`).
 * @template {keyof HTMLElementTagNameMap} K
 * @param {K} tag
 * @param {string} [cls]
 * @param {string} [text]
 * @returns {HTMLElementTagNameMap[K]}
 */
function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  return node;
}

/** @param {string} text @returns {HTMLElement} */
const strong = (text) => el('strong', '', text);

/**
 * Append a mix of strings (→ text nodes) and elements to a parent.
 * @param {HTMLElement} parent
 * @param {(string | HTMLElement)[]} parts
 */
function fill(parent, parts) {
  for (const part of parts) {
    parent.append(typeof part === 'string' ? document.createTextNode(part) : part);
  }
  return parent;
}

/* ---- Step activation helpers ---- */

/**
 * Open a popover behind an aria-expanded trigger; return the closer.
 * @param {string} selector
 * @returns {() => void}
 */
const toggleOpen = (selector) => {
  const trigger = document.querySelector(selector);
  if (trigger instanceof HTMLElement && trigger.getAttribute('aria-expanded') !== 'true') {
    trigger.click();
  }
  return () => {
    const t = document.querySelector(selector);
    if (t instanceof HTMLElement && t.getAttribute('aria-expanded') === 'true') t.click();
  };
};

/**
 * A panel's sidebar row.
 * @param {string} panelId
 * @returns {HTMLElement | null}
 */
const panelRow = (panelId) =>
  /** @type {HTMLElement | null} */ (
    document.querySelector(`.panel-rail-button[data-panel-id="${panelId}"]`)
  );

/**
 * Show a panel by pressing its sidebar row. A click on the ACTIVE row
 * toggles the panel closed, so only click to open. Panels deliberately stay
 * where the tour put them (no cleanup) — ending on open Artifacts is the
 * point.
 * @param {string} panelId
 * @returns {null}
 */
const showPanel = (panelId) => {
  const btn = panelRow(panelId);
  if (btn && !btn.classList.contains('active')) btn.click();
  return null;
};

/** @param {Element | null} node @returns {node is HTMLElement} */
const visible = (node) => {
  if (!(node instanceof HTMLElement)) return false;
  const r = node.getBoundingClientRect();
  return r.width > 0 && r.height > 0;
};

/* ---- Copy ---- */

/**
 * The chip's own words — target name and write state as currently rendered.
 * Reading the DOM keeps the tour and the chip incapable of disagreeing.
 * @returns {{name: string, state: string} | null}
 */
const chipFacts = () => {
  const short = document.querySelector('.control-target-chip .ctc-short');
  const state = document.querySelector('.control-target-chip .ctc-state');
  if (!short || !state) return null;
  return { name: (short.textContent || '').trim(), state: (state.textContent || '').trim() };
};

/**
 * @typedef {Object} TourStep
 * @property {() => Element | null} anchor
 * @property {string} title
 * @property {() => (string | HTMLElement)[]} body
 * @property {(() => (() => void) | null)} [activate]
 * @property {() => (Element | null)[]} [extras]
 * @property {'right'} [place]
 * @property {string} [foot]
 * @property {() => string[]} [chips] resolved at render, not at module load —
 *   the prompts on offer follow the machine this deployment stands on, and that
 *   can change under a tour that is already open.
 */

/**
 * A step's anchor, but only when it is on the page and not inside a
 * `[hidden]` subtree. The sidebar keeps some controls in the DOM while they
 * are withdrawn (the Docs link until a docs URL is known), so presence alone
 * would spotlight a box that is not on screen. The test is deliberately not
 * a measurement: live chrome can measure zero for a frame while it lays out,
 * and dropping it then would be the quieter failure.
 *
 * @param {TourStep} step
 * @returns {Element | null}
 */
const liveAnchor = (step) => {
  const node = step.anchor();
  return node && !node.closest('[hidden]') ? node : null;
};

/** @type {TourStep[]} */
const STEPS = [
  {
    anchor: () => document.querySelector('.terminal-card'),
    title: 'Ask in plain language',
    body: () => {
      const parts = ['This terminal lets you talk to the ', strong('OSPREY agent'), '.'];
      // Read here, not at module load: the chip's kind settles after boot, and
      // a card built from a stale kind would name the wrong machine's values.
      const sentence = capabilitySentence();
      if (sentence) parts.push(` ${sentence}`);
      return parts;
    },
    foot: 'Enter sends · Esc interrupts the agent at any time.',
  },
  {
    anchor: () => document.querySelector('#sidebar-toggle'),
    place: 'right',
    title: 'The sidebar',
    body: () => [
      'The top of the sidebar holds the agent and its sessions; ',
      strong('Apps'),
      ' holds the other panels. Hide the labels with this button or ',
      strong(hintFor('sidebar-toggle')),
      ' to give the work more room.',
    ],
  },
  {
    // With no control target the block holds only the health dot: nothing to tour.
    anchor: () =>
      document.documentElement.dataset.controlTarget === 'off'
        ? null
        : document.querySelector('#sidebar-target'),
    activate: () => toggleOpen('.control-target-chip'),
    extras: () => [document.querySelector('#control-target-popover:not([hidden])')],
    place: 'right',
    title: 'Your control target',
    body: () => {
      // The chip's own names (D4), lower-cased to sit inside the sentence.
      /** @param {string} kind */
      const name = (kind) => strong(KIND_WORDS[kind].toLowerCase());
      const parts = [
        'The deployment points at one control target: the ',
        name(KIND_REAL),
        ' machine, a ',
        name(KIND_REHEARSAL),
        ' (a copy of the real controls — nothing moves), or a ',
        name(KIND_SIMULATOR),
        '.',
      ];
      const c = chipFacts();
      if (c) {
        parts.push(
          ' This deployment is currently on ',
          strong(c.name),
          ' — ',
          strong(c.state),
          '.'
        );
      }
      parts.push(' Click it to see the details, turn writes on or off, or switch targets.');
      return parts;
    },
  },
  {
    anchor: () => document.querySelector('#command-palette-btn'),
    place: 'right',
    title: 'Search everything',
    body: () => {
      // The chord this viewer's platform actually binds (palette-boot.js reads
      // the same helper), never the macOS spelling on every machine.
      const parts = [
        'Press ',
        strong(paletteChord()),
        ' to search settings, panels, and actions. The fastest way to find anything in this terminal.',
      ];
      if (!isMacPlatform()) {
        // Off macOS the chord is Ctrl+K, which inside the terminal stays
        // readline's kill-line — so it is bound outside the terminal only.
        parts.push(' It works outside the terminal; inside it, use this button.');
      }
      return parts;
    },
  },
  {
    anchor: () => panelRow('artifacts'),
    activate: () => showPanel('artifacts'),
    extras: () => [document.querySelector('iframe[data-panel-id="artifacts"]')],
    place: 'right',
    title: 'Your workspace',
    body: () => [
      'Everything the agent produces — plots, data files, reports — lands in ',
      strong(panelLabel('artifacts', 'Artifacts')),
      ', listed here in the sidebar, ready to open or download.',
    ],
    foot: '＋ Add panel, under Apps, adds more panels.',
  },
  {
    anchor: () => panelRow('okf'),
    activate: () => showPanel('okf'),
    extras: () => [document.querySelector('iframe[data-panel-id="okf"]')],
    place: 'right',
    title: 'Facility knowledge',
    body: () => [
      strong(panelLabel('okf', 'Knowledge')),
      ' holds this facility’s curated documentation, the same material the agent consults when you ask about the machine. Browse it directly here.',
    ],
  },
  {
    anchor: () => panelRow('ariel'),
    activate: () => showPanel('ariel'),
    extras: () => [document.querySelector('iframe[data-panel-id="ariel"]')],
    place: 'right',
    title: 'The logbook',
    body: () => [
      strong(panelLabel('ariel', 'Ariel')),
      ' searches the electronic logbook. Ask the agent what happened on a shift, or search it yourself here.',
    ],
    foot: 'Tip: right-click any sidebar row → “Open in new window” to move the panel into its own window.',
  },
  {
    anchor: () => document.querySelector('#panel-feedback-btn'),
    place: 'right',
    title: 'Something wrong? Tell us',
    body: () => ['If something is not working as you expect, please let us know.'],
    foot: 'Tip: save it as Local, then paste the record id into your coding-agent session to have it looked at.',
  },
  // Where Requests are available the Feedback row is hidden and this row
  // takes its place; only one of the two steps is ever live.
  {
    anchor: () => document.querySelector('#panel-requests-btn'),
    place: 'right',
    title: 'Something wrong? Tell us',
    body: () => [
      strong('Requests'),
      ' reaches the people who run this deployment. Their answers come back here.',
    ],
    foot: 'Something broken: New request → Problem.',
  },
  {
    anchor: () => document.querySelector('.terminal-card'),
    title: 'Try it',
    body: () => ['Pick a question to start.'],
    chips: starterPrompts,
    foot: 'Retake this tour any time from ☰ More in the sidebar.',
  },
];

/* ---- Engine ---- */

const tour = {
  open: false,
  i: -1, // -1 = invite card
  /** @type {TourStep[]} */
  steps: [],
  /** @type {Record<string, HTMLElement>} */
  els: {},
  /** @type {((e: KeyboardEvent) => void) | null} */
  keyHandler: null,
  /** @type {number | null} */
  activatedStep: null,
  /** @type {(() => void) | null} */
  activeCleanup: null,
  /**
   * The spotlight layer while a step shows (`els.spot` is its element).
   * @type {ReturnType<typeof createSpotlight> | null}
   */
  spotlight: null,

  runCleanup() {
    if (this.activeCleanup) this.activeCleanup();
    this.activeCleanup = null;
    this.activatedStep = null;
  },

  /** @param {boolean} [withInvite] start at the invite card (default) or step 0 */
  start(withInvite = true) {
    this.steps = STEPS.filter((s) => liveAnchor(s));
    if (this.steps.length === 0) return;
    this.open = true;
    this.i = withInvite ? -1 : 0;
    this.render();
  },

  stop() {
    this.runCleanup();
    this.open = false;
    if (this.els.card) removeFocusTrap(this.els.card);
    Object.values(this.els).forEach((node) => node.remove());
    this.els = {};
    if (this.keyHandler) {
      document.removeEventListener('keydown', this.keyHandler);
      this.keyHandler = null;
    }
  },

  finish() {
    // Completing the tour counts as "seen" under the `once` policy; an
    // Esc/✕ mid-tour does not — the invite returns next load.
    if (facts.policy === 'once') setDismissed(true);
    this.stop();
  },

  next() {
    if (this.i >= this.steps.length - 1) return this.finish();
    this.i++;
    this.render();
  },

  back() {
    this.i = this.i <= 0 ? -1 : this.i - 1;
    this.render();
  },

  /** @param {string} name @param {string} cls */
  ensure(name, cls) {
    if (!this.els[name]) {
      const node = el('div', cls);
      document.body.appendChild(node);
      this.els[name] = node;
    }
    return this.els[name];
  },

  /** @param {...string} names */
  drop(...names) {
    for (const n of names) {
      if (this.els[n]) {
        if (n === 'card') removeFocusTrap(this.els[n]);
        this.els[n].remove();
        delete this.els[n];
      }
    }
  },

  ensureKeys() {
    if (this.keyHandler) return;
    this.keyHandler = (e) => {
      if (!this.open) return;
      if (e.key === 'Escape') this.stop();
      else if ((e.key === 'ArrowRight' || e.key === 'Enter') && this.i >= 0) {
        // Enter on a focused button already clicks it; only treat Enter as
        // "next" when focus is not on an interactive tour control.
        if (e.key === 'Enter' && e.target instanceof HTMLElement && e.target.closest('button')) {
          return;
        }
        this.next();
      } else if (e.key === 'ArrowLeft') this.back();
    };
    document.addEventListener('keydown', this.keyHandler);
  },

  /** Build the shared card shell; returns {card, body} to fill. */
  rebuildCard() {
    const card = this.ensure('card', 'tour-card');
    removeFocusTrap(card);
    card.replaceChildren();
    card.setAttribute('role', 'dialog');
    card.setAttribute('aria-modal', 'true');
    return card;
  },

  render() {
    this.ensureKeys();
    if (this.i === -1) return this.renderInvite();
    this.drop('veil');

    const step = this.steps[this.i];
    // Re-resolved every render, through the same test start() used: a step's
    // anchor can leave the page or be hidden while the tour is open.
    const target = liveAnchor(step);
    if (!target) return this.next();

    if (this.activatedStep !== this.i) {
      this.runCleanup();
      this.activatedStep = this.i;
      this.activeCleanup = step.activate ? step.activate() : null;
      const entered = this.i;
      setTimeout(() => {
        if (this.open && this.i === entered) this.render();
      }, SETTLE_MS);
    }

    // Spotlight parts: the anchor plus whatever its activation revealed.
    // Falls back to the bare anchor when nothing measures visible (a
    // zero-rect anchor must still produce a finite union). The spotlight is
    // their union; the card is placed against their bounding box.
    const parts = [target, ...(step.extras ? step.extras() : [])].filter(visible);
    const rects = (parts.length ? parts : [target]).map((p) => p.getBoundingClientRect());
    const top0 = Math.min(...rects.map((q) => q.top));
    const left0 = Math.min(...rects.map((q) => q.left));
    const right0 = Math.max(...rects.map((q) => q.right));
    const bottom0 = Math.max(...rects.map((q) => q.bottom));

    if (!this.spotlight || !this.els.spot) {
      this.spotlight = createSpotlight();
      this.els.spot = this.spotlight.el;
      document.body.appendChild(this.spotlight.el);
    }
    this.spotlight.move(
      rects.map(({ left, top, right, bottom }) => ({ left, top, right, bottom }))
    );
    this.ensure('blocker', 'tour-blocker');

    const card = this.rebuildCard();
    card.classList.remove('centered');
    const titleId = 'tour-step-title';
    card.setAttribute('aria-labelledby', titleId);

    const cancel = el('button', 'tour-x', '✕');
    cancel.type = 'button';
    cancel.title = 'End the tour';
    cancel.setAttribute('aria-label', 'End the tour');
    cancel.onclick = () => this.stop();

    const kicker = el('div', 'tour-kicker', `Step ${this.i + 1} of ${this.steps.length}`);
    const title = el('h3', 'tour-title', step.title);
    title.id = titleId;
    const body = fill(el('p', 'tour-body'), step.body());

    card.append(cancel, kicker, title, body);

    // A step that offers no prompt renders no strip: an empty `.tour-chips`
    // would be a gap under the body with nothing in it.
    const prompts = step.chips ? step.chips() : [];
    if (prompts.length) card.appendChild(chipRow(prompts));
    if (step.foot) card.appendChild(el('div', 'tour-foot', step.foot));

    const nav = el('div', 'tour-nav');
    const backBtn = el('button', 'tour-btn ghost', 'Back');
    backBtn.type = 'button';
    if (this.i === 0) backBtn.disabled = true;
    backBtn.onclick = () => this.back();
    const dots = el('div', 'tour-dots');
    this.steps.forEach((_, k) => {
      dots.appendChild(el('span', `tour-dot${k === this.i ? ' on' : ''}`));
    });
    const last = this.i === this.steps.length - 1;
    const nextBtn = el('button', 'tour-btn primary', last ? 'Done' : 'Next');
    nextBtn.type = 'button';
    nextBtn.onclick = () => this.next();
    nav.append(backBtn, dots, nextBtn);
    card.appendChild(nav);

    // Position: 'right' steps sit beside the spotlight (their anchor is in
    // the sidebar, and an activated popover opens beside it); otherwise below
    // when there is room, else above. Clamped to the viewport.
    const cw = 372;
    const margin = 12;
    card.style.visibility = 'hidden';
    card.style.top = '0px';
    card.style.left = '0px';
    const ch = card.getBoundingClientRect().height || 200;
    let top;
    let left;
    if (step.place === 'right' && right0 + margin + cw <= window.innerWidth - 12) {
      top = Math.min(Math.max(12, top0), window.innerHeight - ch - 12);
      left = right0 + margin;
    } else {
      top = bottom0 + margin;
      if (top + ch > window.innerHeight - 40) top = Math.max(12, top0 - ch - margin);
      left = left0 + (right0 - left0) / 2 - cw / 2;
      left = Math.min(Math.max(12, left), window.innerWidth - cw - 12);
    }
    Object.assign(card.style, { top: `${top}px`, left: `${left}px`, visibility: '' });

    installFocusTrap(card);
    nextBtn.focus();
  },

  renderInvite() {
    this.runCleanup();
    this.drop('spot', 'blocker');
    this.ensure('veil', 'tour-veil');

    const card = this.rebuildCard();
    card.classList.add('centered');
    const titleId = 'tour-invite-title';
    card.setAttribute('aria-labelledby', titleId);

    const title = el('h3', 'tour-title', 'New here?');
    title.id = titleId;
    const body = el(
      'p',
      'tour-body',
      'A two-minute tour of this terminal — what you’re talking to, what it may do, and how to ask.'
    );

    const actions = el('div', 'tour-invite-actions');
    const take = el('button', 'tour-btn primary', 'Take the tour');
    take.type = 'button';
    take.onclick = () => {
      this.i = 0;
      this.render();
    };
    // Under `always` there is no permanent dismissal — the skip is "Not now".
    const skip = el('button', 'tour-btn', facts.policy === 'always' ? 'Not now' : 'Skip');
    skip.type = 'button';
    actions.append(take, skip);
    card.append(title, body, actions);

    if (facts.policy === 'once') {
      const remember = el('label', 'tour-remember');
      const box = el('input');
      box.setAttribute('type', 'checkbox');
      remember.append(box, document.createTextNode(' Don’t show this again'));
      card.appendChild(remember);
      skip.onclick = () => {
        setDismissed(/** @type {HTMLInputElement} */ (box).checked);
        this.stop();
      };
    } else {
      skip.onclick = () => this.stop();
    }

    installFocusTrap(card);
    take.focus();
  },
};

window.addEventListener('resize', () => {
  if (tour.open && tour.i >= 0) tour.render();
});

/* ---- Public seams ---- */

/**
 * Start the tour on demand (☰ More in the sidebar, command palette),
 * regardless of the invite policy. Restarts from the first step when already open.
 */
export function startTour() {
  tour.stop();
  tour.start(false);
}

/**
 * Record the invite policy and arm the automatic invite.
 *
 * Called once from panel-manager's boot with the `GET /api/panels` payload
 * (the page's ONE round trip). A null/failed payload leaves the tour
 * on-demand only — the invite never fires on guessed facts. The automatic
 * invite is additionally suppressed on embedded pages (the shell inside a
 * dashboard is not a first visit).
 *
 * The same payload reaches first-contact.js through its own `setFacts`, which
 * panel-manager calls whether or not this one returns early: what the cards
 * say must not depend on whether the tour is on offer.
 *
 * @param {{tour?: {policy?: unknown}} | null | undefined} panelsPayload
 */
export function applyTourConfig(panelsPayload) {
  const cfg = panelsPayload?.tour;
  if (!cfg) return;
  facts = { policy: typeof cfg.policy === 'string' ? cfg.policy : 'never' };

  const invite = facts.policy === 'always' || (facts.policy === 'once' && !isDismissed());
  if (!invite || document.body.classList.contains('embedded')) return;
  setTimeout(() => {
    if (!tour.open) tour.start();
  }, INVITE_DELAY_MS);
}
