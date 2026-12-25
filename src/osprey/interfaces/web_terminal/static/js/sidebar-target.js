// @ts-check
/* OSPREY Web Terminal — the sidebar's control-system block
 *
 * The block under the OSPREY mark that answers, at one place in every view,
 * "where does a write land, would it be refused, and does a program wait for
 * me": the control-target chip (control-target-chip.js, mounted into
 * `#sidebar-target`), dressed as one row — the machine's glyph, the chip's own
 * name and writes pill (the chip's state dot inside it, before the word) and a
 * ⇕ caret.
 *
 * Everything the chip says stays the chip's: this module never writes its
 * name, its state or its accessible name. It adds decoration (aria-hidden),
 * the chip's tooltip text, which repeats {@link targetReading} (`data-tip` is
 * the machine's name, `data-tip-detail` the rest: `Control system: Simulator,
 * writes asked`), and the programs' write requests that wait for this login.
 * The design system's tooltip layer shows the detail alone while the sidebar
 * shows its labels, both when it is collapsed, and nothing while the chip's
 * popover is open.
 *
 * **Write requests.** The count is the posture route's
 * (`write_requests_waiting`, read by the chip, never polled here). While N > 0
 * requests wait, a count badge rides the glyph's corner (the collapsed sidebar
 * shows it too) and the row grows a second line, `N write requests waiting ·
 * Review`, a button of its own below the chip; the block takes the accent tone.
 * The line, and a press on the badge, open the review dialog
 * (write-request-review.js); the chip itself still opens its popover, whose
 * Programs section lists the same requests. Requests that wait on the V2
 * authorization server (write-watch.js) count too; while there are any, the
 * line and the badge open the popover. The chip's `aria-describedby`
 * names the line's words while there is a count. With no request waiting the
 * row is as it was.
 *
 * Where the deployment has no control-target picker (`html[data-control-target
 * ="off"]`), no chip mounts and the block stays empty.
 */

import { icon } from '/design-system/js/icons.js';
import { getChipElement, getState, subscribe, targetReading } from './control-target-chip.js';
import { closeControlTargetPopover } from './control-target-popover.js';
import { openWriteRequestReview } from './write-request-review.js';
import { subscribeWriteWatch, watchedWaiting } from './write-watch.js';

/** The id of the line's words, which describe the chip while requests wait. */
const REQUESTS_TEXT_ID = 'sidebar-target-requests-text';

/** The most the badge spells out; more reads `99+`. */
const BADGE_MAX = 99;

/** The glyph, the badge and the caret this module put on the chip, and the line. */
/** @type {Element[]} */
let decorations = [];
/** @type {HTMLElement | null} */
let badge = null;
/** @type {HTMLButtonElement | null} */
let line = null;
/** @type {HTMLElement | null} */
let lineText = null;
let started = false;
/** @type {(() => void) | null} */
let unsubscribeChip = null;
/** @type {(() => void) | null} */
let unsubscribeWatch = null;

/**
 * Show what waits: the review dialog in place of the chip's popover, which
 * closes first. Requests on the authorization server are not answered here, so
 * while there are any the popover opens instead, which lists both kinds.
 */
function review() {
  closeControlTargetPopover();
  if (watchedWaiting().length) getChipElement()?.click();
  else openWriteRequestReview();
}

/**
 * How many write requests wait: those for this login, as the chip last read
 * them (0 when the answer says none or says nothing readable), and those on the
 * authorization server, which anybody who may write can answer.
 * @returns {number}
 */
export function requestsWaiting() {
  const n = getState()?.write_requests_waiting;
  const here = typeof n === 'number' && Number.isInteger(n) && n > 0 ? n : 0;
  return here + watchedWaiting().length;
}

/**
 * The words for *n* waiting requests.
 * @param {number} n
 * @returns {string}
 */
export function requestsSentence(n) {
  return `${n} write request${n === 1 ? '' : 's'} waiting`;
}

/**
 * Dress the chip as the block's one row: the glyph (with the count badge on
 * its corner) first and the caret last.
 * @param {HTMLElement} chip
 */
function decorateChip(chip) {
  const glyph = document.createElement('span');
  glyph.className = 'ctc-machine-glyph sidebar-target-glyph';
  glyph.setAttribute('aria-hidden', 'true');
  badge = document.createElement('span');
  badge.className = 'sidebar-target-badge';
  badge.setAttribute('aria-hidden', 'true');
  badge.hidden = true;
  // A press on the count opens the requests, not the popover (an open one
  // closes); the chip's own click (and the keyboard) still opens the popover.
  badge.addEventListener('click', (event) => {
    event.stopPropagation();
    review();
  });
  const caret = icon('chevrons-ud');
  caret.classList.add('sidebar-target-caret');
  chip.prepend(glyph, badge);
  chip.append(caret);
  decorations = [glyph, badge, caret];
}

/** @returns {HTMLButtonElement} the line that says how many requests wait */
function buildLine() {
  const button = /** @type {HTMLButtonElement} */ (document.createElement('button'));
  button.type = 'button';
  button.className = 'sidebar-target-requests';
  button.hidden = true;
  lineText = document.createElement('span');
  lineText.className = 'sidebar-target-requests-text';
  lineText.id = REQUESTS_TEXT_ID;
  const go = document.createElement('span');
  go.className = 'sidebar-target-requests-go';
  go.textContent = 'Review';
  button.append(lineText, go);
  button.addEventListener('click', review);
  return button;
}

/** Keep the tooltip text and the requests in step with the chip's reading. */
function paint() {
  const chip = getChipElement();
  if (!chip) return;
  const reading = targetReading();
  const n = reading ? requestsWaiting() : 0;
  const sentence = requestsSentence(n);
  if (!reading) {
    delete chip.dataset.tip;
    delete chip.dataset.tipDetail;
  } else {
    chip.dataset.tip = reading.name;
    chip.dataset.tipDetail =
      `Control system: ${reading.name}, ${reading.state}` + (n ? ` · ${sentence}` : '');
  }
  const host = chip.closest('#sidebar-target');
  if (host instanceof HTMLElement) host.dataset.requests = String(n > 0);
  if (badge) {
    badge.hidden = n === 0;
    badge.textContent = n > BADGE_MAX ? `${BADGE_MAX}+` : String(n);
  }
  if (line && lineText) {
    line.hidden = n === 0;
    lineText.textContent = sentence;
  }
  if (n) chip.setAttribute('aria-describedby', REQUESTS_TEXT_ID);
  else chip.removeAttribute('aria-describedby');
}

/**
 * Lay out the control-system block around the chip mounted in
 * `#sidebar-target`. Call once, after the chip's init. No-op without the block.
 * @returns {void}
 */
export function initSidebarTarget() {
  const host = document.getElementById('sidebar-target');
  if (!host || started) return;
  started = true;
  const chip = getChipElement();
  if (!chip || !host.contains(chip)) {
    host.dataset.target = 'none';
    return;
  }
  decorateChip(chip);
  line = buildLine();
  host.append(line);
  unsubscribeChip = subscribe(paint);
  unsubscribeWatch = subscribeWriteWatch(paint);
  paint();
  host.dataset.target = 'chip';
}

/**
 * Take the block's additions back off the page, for a page that tears the
 * block down (tests).
 * @returns {void}
 */
export function teardownSidebarTarget() {
  unsubscribeChip?.();
  unsubscribeChip = null;
  unsubscribeWatch?.();
  unsubscribeWatch = null;
  for (const node of decorations) node.remove();
  decorations = [];
  line?.remove();
  getChipElement()?.removeAttribute('aria-describedby');
  line = null;
  lineText = null;
  badge = null;
  started = false;
}
