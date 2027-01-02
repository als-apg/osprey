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
 * A digest of `kind: "tool"` is a view of a plotting tool. Its card shows the
 * view's signals from the digest and has no writes to load.
 *
 * Inside the web terminal each card also offers to open its view again. The
 * terminal says whether that can be done and with which URL; it alone answers
 * `/screen-status`, so a reader on its own does not ask and offers nothing.
 *
 * `reader.js` imports this module, which registers the section on load.
 */

import { api, ApiError } from './api.js';
import { escapeHtml, formatTimestamp } from './components.js';
import { registerReaderSection } from './reader-seam.js';
import { facilityDayKey, formatFacilityTime } from '/design-system/js/facility-time.js';

/** The screen category that holds an operator's personal drafts. */
const DRAFT_CATEGORY = 'drafts';

/** The terminal's panel that shows screens. */
const SCREEN_PANEL = 'canopy';

/** What CANOPY calls its tools. @type {Record<string, string>} */
const TOOL_LABELS = { correlation: 'Correlation', trace: 'Data Browser', waveform: 'Waveform' };

/** Why CANOPY cannot open a tool's record. @type {Record<string, string>} */
const TOOL_REASONS = {
  tool_missing: 'CANOPY does not have the tool, or the tool keeps no records',
  settings_version: 'the tool cannot read the version of its settings in this record',
};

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
 * @param {any} digest
 * @returns {boolean} Whether the record is of a tool's view, not of a screen
 */
function isTool(digest) {
  return digest.kind === 'tool';
}

/**
 * What was cut from any record.
 * @param {any} digest
 * @returns {string[]}
 */
function cutNotices(digest) {
  const notices = [];
  if (digest.truncated) notices.push('Record cut to its size limit');
  if (digest.channelsTruncated) notices.push('Channel list cut to its size limit');
  return notices;
}

/**
 * What limits a screen's record, one notice per fact.
 * @param {any} digest
 * @returns {string[]}
 */
function screenNotices(digest) {
  const notices = [];
  if (digest.valueSource !== 'live') {
    notices.push(`Values not live: ${digest.valueSource || 'unknown source'}`);
  }
  if (digest.screen?.category === DRAFT_CATEGORY) notices.push('Personal draft screen');
  return [...notices, ...cutNotices(digest)];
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
 * The frame every record's card has.
 * @param {any} digest
 * @param {number} total - The entry's number of records
 * @param {object} parts
 * @param {string} parts.kind - What the heading calls the record
 * @param {string} parts.title
 * @param {string} parts.target - The control target, or several
 * @param {string} parts.facts - HTML of the facts below the control target
 * @param {string[]} parts.notices
 * @param {string} parts.content - HTML of the writes or signals, with their heading
 * @returns {string} HTML string
 */
function renderCard(digest, total, { kind, title, target, facts, notices, content }) {
  const heading = total > 1 ? `${kind} ${digest.n} of ${total}` : kind;
  return `
    <div class="entry-detail-content entry-thread screen-record" data-screen-record="${escapeHtml(digest.n)}">
      <h4>${escapeHtml(heading)}</h4>
      <div class="screen-record-title" data-record-title>${escapeHtml(title)}</div>
      <dl class="screen-record-facts">
        <dt>Control target</dt><dd data-record-target>${escapeHtml(target)}</dd>
        ${facts}
      </dl>
      ${notices.map(renderNotice).join('')}
      ${content}
    </div>`;
}

/**
 * One record's card; a screen's writes are still loading.
 * @param {any} digest - One item of the entry's `screen_records`
 * @param {number} total - The entry's number of records
 * @returns {string} HTML string
 */
export function renderScreenRecord(digest, total) {
  if (isTool(digest)) return renderToolRecord(digest, total);
  const origin = digest.origin === 'headless' ? 'Headless render' : 'Operator window';
  return renderCard(digest, total, {
    kind: 'Screen record',
    title: digest.screen?.title || digest.screen?.id || '',
    target: targetName(digest.target),
    facts: `
        <dt>Captured</dt><dd data-record-captured>${escapeHtml(formatTimestamp(digest.capturedAt))}</dd>
        <dt>Source</dt><dd data-record-origin>${origin}</dd>`,
    notices: screenNotices(digest),
    content: `
      <h4 data-record-writes-heading>Writes</h4>
      <div data-record-writes><div class="screen-record-note">Loading writes</div></div>`,
  });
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

/** @type {import('/design-system/js/facility-time.js').FacilityTimeOptions} */
const TIME_OF_DAY = { hour: '2-digit', minute: '2-digit', second: '2-digit' };

/**
 * @param {string} at - ISO time
 * @returns {string} Date and time to the second, in the facility zone
 */
function exactTime(at) {
  return (
    formatFacilityTime(at, {
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
      ...TIME_OF_DAY,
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
          <td class="screen-record-nowrap">${escapeHtml(exactTime(w.at))}</td>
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
 * @param {string[]} values
 * @returns {string[]} Each value once, in order
 */
const distinct = (values) => [...new Set(values)];

/**
 * Where the view's data was taken, one `{target, valueSource}` per curve. The
 * digest's own describe the curves measured in the view, so with every curve
 * recorded they are left out.
 * @param {any} digest - A tool's digest
 * @returns {any[]}
 */
function dataOrigins(digest) {
  if (digest.curves.length === 0) return [digest];
  return digest.curves.map((/** @type {any} */ curve) => curve.recorded ?? digest);
}

/**
 * What limits a tool's record, one notice per fact.
 * @param {any} digest
 * @returns {string[]}
 */
function toolNotices(digest) {
  const notices = [];
  const references = digest.curves.map((/** @type {any} */ c) => c.reference?.recorded);
  const states = [...dataOrigins(digest), ...references.filter(Boolean)].map((o) => o.valueSource);
  const notLive = states.filter((state) => state !== 'live');
  if (notLive.length > 0) {
    const which = notLive.length === states.length ? 'Values' : 'Some values';
    notices.push(`${which} not live: ${distinct(notLive).join(', ')}`);
  }
  // A source count the tool does not know is null, which compares as 0.
  const reduced = digest.curves.some(
    (/** @type {any} */ { counts }) => counts.kept < Math.max(counts.source, counts.drawn)
  );
  if (reduced) notices.push('Data reduced: not every point is in the record');
  notices.push(...cutNotices(digest));
  if (digest.stripCharts) notices.push('Statistics strip charts: only in the picture');
  return notices;
}

/**
 * @param {any} time - `{at}` or `{from, to}`
 * @returns {string} To the second; the date once when both ends share it
 */
function periodText(time) {
  if ('at' in time) return exactTime(time.at);
  const from = exactTime(time.from);
  const to = exactTime(time.to);
  if (from === to) return from;
  const sameDay = facilityDayKey(time.from) === facilityDayKey(time.to);
  return `${from} to ${(sameDay && formatFacilityTime(time.to, TIME_OF_DAY)) || to}`;
}

/**
 * What the view's data covers: periods that overlap as one, others side by
 * side. A reference has a time of its own and does not count.
 * @param {any[]} curves
 * @returns {string[]}
 */
function dataTimes(curves) {
  const periods = curves
    .filter(({ role, time }) => role !== 'reference' && time)
    .map(({ time }) => ('at' in time ? { from: time.at, to: time.at } : { ...time }))
    .sort((a, b) => Date.parse(a.from) - Date.parse(b.from));
  /** @type {{from: string, to: string}[]} */
  const merged = [];
  for (const period of periods) {
    const last = merged.at(-1);
    if (!last || !(Date.parse(period.from) <= Date.parse(last.to))) merged.push(period);
    else if (Date.parse(period.to) > Date.parse(last.to)) last.to = period.to;
  }
  return distinct(merged.map(periodText));
}

/**
 * @param {any} origin - What holds the data's `target` and `valueSource`
 * @returns {string}
 */
function originText({ target, valueSource }) {
  const state = valueSource === 'live' ? 'live values' : `values not live (${valueSource})`;
  return `control target ${targetName(target)}, ${state}`;
}

/**
 * @param {any} recorded - The record a curve or reference was first logged in
 * @returns {string}
 */
function recordedText(recorded) {
  // `<n>-<entry id>`; the id may hold hyphens too.
  const source = /^(\d+)-(.+)$/s.exec(recorded.source);
  const record = source ? `${source[1]} of entry ${source[2]}` : recorded.source;
  return `record ${record}, ${originText(recorded)}`;
}

/**
 * @param {any} curve
 * @param {any} digest
 * @param {boolean} mixed - Whether the view's data has more than one origin
 * @returns {string} HTML string
 */
function renderSignal(curve, digest, mixed) {
  const { channel, xChannel, recorded, reference, counts } = curve;
  // A recorded curve's label also holds a time, in UTC.
  const name = (recorded && channel) || curve.label || channel || '';
  const notes = [];
  if (curve.role === 'held') notes.push('Frozen shot');
  if (curve.role === 'reference') notes.push('Reference');
  if (!channel) notes.push('Formula');
  else if (!name.includes(channel)) notes.push(channel);
  // An entry of an earlier release does not have the key.
  if (xChannel) notes.push(`Against ${xChannel}`);
  if (recorded) notes.push(`From ${recordedText(recorded)}`);
  else if (mixed) notes.push(`Taken in this view, ${originText(digest)}`);
  // The state is the channel's at the time of logging, not that of older data.
  if (!recorded && curve.role !== 'held' && curve.connected === false) notes.push('Disconnected');
  if (reference?.recorded) {
    const time = reference.time ? periodText(reference.time) : 'no data';
    notes.push(`Reference: ${time}, from ${recordedText(reference.recorded)}`);
  }
  return `
        <tr>
          <td>
            <div data-signal-name>${escapeHtml(name)}</div>
            ${notes.map((note) => `<div class="screen-record-note" data-signal-note>${escapeHtml(note)}</div>`).join('')}
          </td>
          <td>${escapeHtml(curve.time ? periodText(curve.time) : 'no data drawn')}</td>
          <td>${escapeHtml(counts.source ?? 'unknown')}</td>
          <td>${escapeHtml(counts.drawn)}</td>
          <td>${escapeHtml(counts.kept)}</td>
        </tr>`;
}

/**
 * @param {any} digest
 * @returns {string} HTML string
 */
function renderSignals(digest) {
  if (digest.curves.length === 0) {
    return '<div class="screen-record-note">No signals recorded</div>';
  }
  const mixed = distinct(dataOrigins(digest).map(originText)).length > 1;
  return `
    <table>
      <thead><tr><th>Signal</th><th>Time</th><th>Points at source</th><th>Drawn</th><th>Kept</th></tr></thead>
      <tbody>${digest.curves.map((/** @type {any} */ curve) => renderSignal(curve, digest, mixed)).join('')}</tbody>
    </table>`;
}

/**
 * The card of a tool's view.
 * @param {any} digest
 * @param {number} total - The entry's number of records
 * @returns {string} HTML string
 */
function renderToolRecord(digest, total) {
  const label = TOOL_LABELS[digest.tool.id] ?? digest.tool.id;
  // A tab without a title of its own is called "Waveform" or "Waveform 2".
  const own = digest.tool.title || label;
  const title = own.startsWith(label) ? own : `${label} (${own})`;
  const targets = distinct(dataOrigins(digest).map(({ target }) => targetName(target)));
  /** @param {string[]} items */
  const lines = (items) => items.map((item) => `<div>${escapeHtml(item)}</div>`).join('');
  const times = dataTimes(digest.curves);
  const settings =
    digest.summary.length > 0
      ? `<dt>Settings</dt><dd data-record-settings>${lines(digest.summary)}</dd>`
      : '';
  return renderCard(digest, total, {
    kind: 'Tool record',
    title,
    target: targets.join(', '),
    facts: `
        <dt>Data</dt><dd data-record-data>${lines(times.length > 0 ? times : ['none drawn'])}</dd>
        <dt>Logged</dt><dd data-record-captured>${escapeHtml(exactTime(digest.capturedAt))}</dd>
        ${settings}`,
    notices: toolNotices(digest),
    content: `
      <h4 data-record-signals-heading>Signals</h4>
      <div class="screen-record-signals" data-record-signals>${renderSignals(digest)}</div>`,
  });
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
 * What the terminal says about opening one tool's view again. Without the panel
 * or with a reason both URLs are null.
 * @typedef {object} ToolStatus
 * @property {boolean} panel - Whether this reader has the CANOPY panel
 * @property {boolean} sameTarget - Whether all data is from the current target
 * @property {string|null} reason - Why CANOPY cannot open the record
 * @property {string|null} reopenUrl - Opens the tool on live signals
 * @property {string|null} showUrl - Opens the tool on the recorded data
 */

/**
 * The notice for a record taken elsewhere than on the current control target.
 * @param {any} target
 * @returns {string}
 */
function otherTargetNotice(target) {
  return target?.binding
    ? `Recorded on ${targetName(target)}, not the current control target`
    : 'Recorded without a known control target';
}

/**
 * What stands between the recorded screen and opening it again.
 * @param {any} digest
 * @param {ScreenStatus} status
 * @returns {string[]}
 */
function screenStatusNotices(digest, status) {
  if (status.screen === 'missing') return ['Screen no longer in the library'];
  if (!status.reopenUrl) return [];
  const notices = [];
  if (status.changed) notices.push('Screen changed since capture');
  if (!status.sameTarget) notices.push(otherTargetNotice(digest.target));
  return notices;
}

/**
 * Why a tool's view cannot be opened, or what to know before opening it.
 * @param {any} digest
 * @param {ToolStatus} status
 * @returns {string[]}
 */
function toolStatusNotices(digest, status) {
  if (status.reason) {
    return [`Cannot be opened: ${TOOL_REASONS[status.reason] ?? status.reason}`];
  }
  if (!status.reopenUrl || status.sameTarget) return [];
  const targets = dataOrigins(digest).map(({ target }) => target);
  // The terminal says only that some data is from elsewhere, not which.
  return distinct(targets.map((target) => JSON.stringify(target))).length > 1
    ? ['Not all data was recorded on the current control target']
    : [otherTargetNotice(targets[0])];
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
 * @param {any} status - A {@link ToolStatus} for a tool, else a {@link ScreenStatus}
 * @returns {DocumentFragment}
 */
function renderStatus(digest, status) {
  const tool = isTool(digest);
  const notices = tool ? toolStatusNotices(digest, status) : screenStatusNotices(digest, status);
  const template = document.createElement('template');
  template.innerHTML = notices.map(renderNotice).join('');
  const buttons = [];
  if (status.reopenUrl) {
    buttons.push(openButton('reopen', tool ? 'Reopen live' : 'Reopen screen', status.reopenUrl));
  }
  if (status.showUrl) buttons.push(openButton('show', 'Show recorded', status.showUrl));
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
 * Ask the terminal about opening one record and show the answer above the
 * card's writes or signals. A 404 is a host without the terminal's route.
 * @param {import('./reader-seam.js').ReaderContext} ctx
 * @param {any} digest
 * @param {Element} card
 */
async function loadStatus(ctx, digest, card) {
  // The card already names a draft, which cannot be opened again.
  if (window.parent === window || digest.screen?.category === DRAFT_CATEGORY) return;
  const heading = card.querySelector('[data-record-writes-heading], [data-record-signals-heading]');
  try {
    const source = `${digest.n}-${encodeURIComponent(ctx.entryId)}`;
    heading?.before(renderStatus(digest, await api.get(`/screen-status/${source}`)));
  } catch (error) {
    if (error instanceof ApiError && error.status === 404) return;
    console.error(`Status of screen record ${digest.n} failed to load:`, error);
    const what = isTool(digest) ? 'the record can be opened' : 'the screen can be reopened';
    heading?.insertAdjacentHTML(
      'beforebegin',
      `<div class="screen-record-note" data-record-status-failed>Could not check whether ${what}</div>`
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
    if (isTool(digests[i])) continue;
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
