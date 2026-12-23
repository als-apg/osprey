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
 * `reader.js` imports this module, which registers the section on load.
 */

import { api } from './api.js';
import { escapeHtml, formatTimestamp } from './components.js';
import { registerReaderSection } from './reader-seam.js';
import { formatFacilityTime } from '/design-system/js/facility-time.js';

/** The screen category that holds an operator's personal drafts. */
const DRAFT_CATEGORY = 'drafts';

/** The most array elements a write's value shows. */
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
 * One record's card, with its writes still loading.
 * @param {any} digest - One item of the entry's `screen_records`
 * @param {number} total - The entry's number of records
 * @returns {string} HTML string
 */
export function renderScreenRecord(digest, total) {
  const heading = total > 1 ? `Screen record ${digest.n} of ${total}` : 'Screen record';
  const origin = digest.origin === 'headless' ? 'Headless render' : 'Operator window';
  const banners = noticesOf(digest)
    .map(
      (text) =>
        `<div class="osprey-banner osprey-banner--warn" data-record-notice><span class="osprey-banner-text">${escapeHtml(text)}</span></div>`
    )
    .join('');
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
      <h4>Writes</h4>
      <div data-record-writes><div class="screen-record-note">Loading writes</div></div>
    </div>`;
}

/**
 * @param {any} value - A write's old or new value; null when unknown
 * @returns {string}
 */
function valueText(value) {
  if (value === null || value === undefined) return 'unknown';
  if (!Array.isArray(value)) return value === '' ? '""' : String(value);
  const shown = value.slice(0, MAX_ELEMENTS).join(', ');
  return value.length > MAX_ELEMENTS ? `[${shown}, …] (${value.length} values)` : `[${shown}]`;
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
    .map(
      (/** @type {any} */ w) => `
        <tr>
          <td class="screen-record-nowrap">${escapeHtml(writeTime(w.at))}</td>
          <td class="font-mono">${escapeHtml(w.channel)}</td>
          <td class="font-mono">${escapeHtml(valueText(w.old))}</td>
          <td class="font-mono">${escapeHtml(valueText(w.new))}</td>
          <td class="screen-record-nowrap">${escapeHtml(String(w.outcome ?? '').replaceAll('_', ' '))}</td>
        </tr>`
    )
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
 * Fill each card's writes. One record at a time: the server checks the whole
 * record list on every request, which takes about a second for a large one.
 * @param {import('./reader-seam.js').ReaderContext} ctx
 * @param {Array<{n: number, slot: Element}>} cards
 */
async function loadWrites(ctx, cards) {
  for (const { n, slot } of cards) {
    if (!ctx.isCurrent()) return;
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
}

registerReaderSection({
  id: 'screen-records',
  render(ctx) {
    const digests = digestsOf(ctx.entry);
    if (digests.length === 0) return '';
    const template = document.createElement('template');
    template.innerHTML = digests.map((d) => renderScreenRecord(d, digests.length)).join('');
    const slots = [...template.content.querySelectorAll('[data-record-writes]')];
    void loadWrites(
      ctx,
      slots.map((slot, i) => ({ n: digests[i].n, slot }))
    );
    return template.content;
  },
});
