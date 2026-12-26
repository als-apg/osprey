// @ts-check
/**
 * ARIEL reader screen-record sections.
 *
 * An after-body reader-seam section for entries whose metadata carries
 * `screen_records` digests: one card per record, in the entry's order. The
 * digest fills a card at once. The writes made through the screen are only in
 * the full record, so they load after the cards are shown; a failed load says
 * so in its card and leaves the rest as it is. An entry without a digest
 * renders nothing.
 *
 * Inside the web terminal each card also offers to open its screen again. The
 * terminal says whether that can be done and with which URL; it alone answers
 * `/screen-status`, so a reader on its own does not ask and offers nothing.
 *
 * `reader.js` imports this module, which registers the section on load.
 */

import { api, ApiError } from './api.js';
import { escapeHtml, formatTimestamp } from './components.js';
import { registerReaderSection } from './reader-seam.js';
import { formatFacilityTime } from '/design-system/js/facility-time.js';

/** The screen category that holds an operator's personal drafts. */
const DRAFT_CATEGORY = 'drafts';

/** The terminal's panel that shows screens. */
const SCREEN_PANEL = 'canopy';

/** The most changed elements an array write shows. */
const MAX_ELEMENTS = 8;

/**
 * @param {any} entry
 * @returns {any[]} The entry's digests, in order
 */
function digestsOf(entry) {
  const digests = entry?.metadata?.screen_records;
  return Array.isArray(digests) ? digests.filter((d) => d && typeof d === 'object') : [];
}

/**
 * What limits the record, one notice per fact.
 * @param {any} digest
 * @returns {string[]}
 */
function noticesOf(digest) {
  const notices = [];
  if (digest.valueSource !== 'live') {
    notices.push(`Values not live: ${digest.valueSource || 'unknown source'}`);
  }
  if (digest.screen?.category === DRAFT_CATEGORY) notices.push('Personal draft screen');
  if (digest.truncated) notices.push('Record cut to its size limit');
  if (digest.channelsTruncated) notices.push('Channel list cut to its size limit');
  return notices;
}

/**
 * @param {any} target - The digest's `{label, binding}`, or null
 * @returns {string}
 */
function targetName(target) {
  return target ? target.label || target.binding || 'unknown' : 'none';
}

/**
 * @param {string} text
 * @returns {string} HTML string
 */
function renderNotice(text) {
  return `<div class="osprey-banner osprey-banner--warn" data-record-notice><span class="osprey-banner-text">${escapeHtml(text)}</span></div>`;
}

/**
 * One record's card, with its writes still loading.
 * @param {any} digest - One item of the entry's `screen_records`
 * @param {number} total - The entry's number of records
 * @returns {string} HTML string
 */
export function renderScreenRecord(digest, total) {
  const heading = total > 1 ? `Screen record ${digest.n} of ${total}` : 'Screen record';
  const origin = digest.origin === 'headless' ? 'Headless render' : 'Operator window';
  const banners = noticesOf(digest).map(renderNotice).join('');
  return `
    <div class="entry-detail-content entry-thread screen-record" data-screen-record="${escapeHtml(digest.n)}">
      <h4>${escapeHtml(heading)}</h4>
      <div class="screen-record-title" data-record-title>${escapeHtml(digest.screen?.title || digest.screen?.id || '')}</div>
      <dl class="screen-record-facts">
        <dt>Control target</dt><dd data-record-target>${escapeHtml(targetName(digest.target))}</dd>
        <dt>Captured</dt><dd data-record-captured>${escapeHtml(formatTimestamp(digest.capturedAt))}</dd>
        <dt>Source</dt><dd data-record-origin>${origin}</dd>
      </dl>
      ${banners}
      <h4 data-record-writes-heading>Writes</h4>
      <div data-record-writes><div class="screen-record-note">Loading writes</div></div>
    </div>`;
}

/**
 * @param {any} value - A write's old or new value; null when unknown
 * @returns {string}
 */
function valueText(value) {
  if (value === null || value === undefined) return 'unknown';
  return value === '' ? '""' : String(value);
}

/**
 * The old and new text of one write. A write of an array lists the elements it
 * changed, each as `[index] value`, then how many more it changed and the
 * array's length.
 * @param {any} write
 * @returns {{old: string, new: string}}
 */
function writeTexts(write) {
  const array = write.array;
  if (!array) return { old: valueText(write.old), new: valueText(write.new) };
  const shown = array.changed.slice(0, MAX_ELEMENTS);
  const more = array.changed.length - shown.length + array.more;
  /** @param {'old' | 'new'} side */
  const list = (side) =>
    shown.map((/** @type {any} */ c) => `[${c.index}] ${valueText(c[side])}`).join(', ');
  const size = `(${more > 0 ? `${more} more changed, ` : ''}${array.length} elements)`;
  return { old: list('old'), new: `${list('new')} ${size}`.trim() };
}

/**
 * @param {string} at - ISO time of a write
 * @returns {string} Date and time to the second, in the facility zone
 */
function writeTime(at) {
  return (
    formatFacilityTime(at, {
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    }) || at
  );
}

/**
 * The writes of a full record, oldest first, with each write's outcome: a
 * refused or unconfirmed write is listed too.
 * @param {any} record - The full screen record
 * @returns {string} HTML string
 */
export function renderWrites(record) {
  const writes = Array.isArray(record?.writes) ? record.writes : [];
  const dropped = record?.truncated?.droppedWrites || 0;
  const note = dropped
    ? `<div class="screen-record-note" data-writes-dropped>Older writes not kept: ${escapeHtml(dropped)}</div>`
    : '';
  if (writes.length === 0) {
    return note || '<div class="screen-record-note">No writes recorded</div>';
  }
  const rows = writes
    .map((/** @type {any} */ w) => {
      const texts = writeTexts(w);
      return `
        <tr>
          <td class="screen-record-nowrap">${escapeHtml(writeTime(w.at))}</td>
          <td class="font-mono">${escapeHtml(w.channel)}</td>
          <td class="font-mono">${escapeHtml(texts.old)}</td>
          <td class="font-mono">${escapeHtml(texts.new)}</td>
          <td class="screen-record-nowrap">${escapeHtml(String(w.outcome ?? '').replaceAll('_', ' '))}</td>
        </tr>`;
    })
    .join('');
  return `${note}
    <div class="screen-record-writes">
      <table>
        <thead><tr><th>Time</th><th>Channel</th><th>Old</th><th>New</th><th>Outcome</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>`;
}

/**
 * What the terminal says about opening one record's screen again.
 * @typedef {object} ScreenStatus
 * @property {boolean} panel - Whether this reader has the CANOPY panel
 * @property {'library'|'draft'|'missing'|null} screen
 * @property {boolean|null} changed - Whether the screen changed since capture
 * @property {boolean} sameTarget - Whether the record is from the current target
 * @property {string|null} reopenUrl - Opens the screen as recorded
 * @property {string|null} restoreUrl - Also offers the recorded setpoints
 */

/**
 * What stands between the recorded screen and opening it again.
 * @param {any} digest
 * @param {ScreenStatus} status
 * @returns {string[]}
 */
function statusNotices(digest, status) {
  if (status.screen === 'missing') return ['Screen no longer in the library'];
  if (!status.reopenUrl) return [];
  const notices = [];
  if (status.changed) notices.push('Screen changed since capture');
  if (!status.sameTarget) {
    notices.push(
      digest.target?.binding
        ? `Recorded on ${targetName(digest.target)}, not the current control target`
        : 'Recorded without a known control target'
    );
  }
  return notices;
}

/**
 * A button that has the terminal show `url` in its CANOPY panel.
 * @param {string} action
 * @param {string} label
 * @param {string} url
 * @returns {HTMLButtonElement}
 */
function openButton(action, label, url) {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'btn btn-secondary btn-sm';
  button.dataset.recordAction = action;
  button.textContent = label;
  button.addEventListener('click', () => {
    window.parent.postMessage(
      { type: 'osprey:navigate', panel: SCREEN_PANEL, url },
      window.location.origin
    );
  });
  return button;
}

/**
 * One record's notices and actions: an action for each URL the terminal gave.
 * @param {any} digest
 * @param {ScreenStatus} status
 * @returns {DocumentFragment}
 */
function renderStatus(digest, status) {
  const template = document.createElement('template');
  template.innerHTML = statusNotices(digest, status).map(renderNotice).join('');
  const buttons = [];
  if (status.reopenUrl) buttons.push(openButton('reopen', 'Reopen screen', status.reopenUrl));
  if (status.restoreUrl) {
    buttons.push(openButton('restore', 'Restore setpoints', status.restoreUrl));
  }
  if (buttons.length > 0) {
    const row = document.createElement('div');
    row.append(...buttons.flatMap((button) => [button, ' ']));
    template.content.append(row);
  }
  return template.content;
}

/**
 * Ask the terminal about one record's screen and show the answer above the
 * card's writes. A 404 is a host without the terminal's route.
 * @param {import('./reader-seam.js').ReaderContext} ctx
 * @param {any} digest
 * @param {Element} card
 */
async function loadStatus(ctx, digest, card) {
  // The card already names a draft, which cannot be opened again.
  if (window.parent === window || digest.screen?.category === DRAFT_CATEGORY) return;
  const heading = card.querySelector('[data-record-writes-heading]');
  try {
    const source = `${digest.n}-${encodeURIComponent(ctx.entryId)}`;
    heading?.before(renderStatus(digest, await api.get(`/screen-status/${source}`)));
  } catch (error) {
    if (error instanceof ApiError && error.status === 404) return;
    console.error(`Status of screen record ${digest.n} failed to load:`, error);
    heading?.insertAdjacentHTML(
      'beforebegin',
      '<div class="screen-record-note" data-record-status-failed>Could not check whether the screen can be reopened</div>'
    );
  }
}

/**
 * Fill one card's writes.
 * @param {import('./reader-seam.js').ReaderContext} ctx
 * @param {number} n
 * @param {Element} card
 */
async function loadWrites(ctx, n, card) {
  const slot = /** @type {Element} */ (card.querySelector('[data-record-writes]'));
  try {
    const record = await api.get(
      `/entries/${encodeURIComponent(ctx.entryId)}/screen-records/${encodeURIComponent(n)}`
    );
    slot.innerHTML = renderWrites(record);
  } catch (error) {
    console.error(`Screen record ${n} failed to load:`, error);
    slot.innerHTML = '<div class="screen-record-note">Writes could not be loaded</div>';
  }
}

/**
 * Complete each card. One request at a time: the server checks the whole
 * record list on every one, which takes about a second for a large list.
 * @param {import('./reader-seam.js').ReaderContext} ctx
 * @param {any[]} digests
 * @param {Element[]} cards
 */
async function loadCards(ctx, digests, cards) {
  for (const [i, card] of cards.entries()) {
    if (!ctx.isCurrent()) return;
    await loadStatus(ctx, digests[i], card);
    if (!ctx.isCurrent()) return;
    await loadWrites(ctx, digests[i].n, card);
  }
}

registerReaderSection({
  id: 'screen-records',
  render(ctx) {
    const digests = digestsOf(ctx.entry);
    if (digests.length === 0) return '';
    const template = document.createElement('template');
    template.innerHTML = digests.map((d) => renderScreenRecord(d, digests.length)).join('');
    void loadCards(ctx, digests, [...template.content.querySelectorAll('[data-screen-record]')]);
    return template.content;
  },
});
