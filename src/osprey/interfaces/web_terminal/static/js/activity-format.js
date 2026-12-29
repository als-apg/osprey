// @ts-check
/* OSPREY Web Terminal — Agent Activity Vocabulary
 *
 * How an agent_activity frame is WORDED. Two surfaces render one — the live
 * line in activity-strip.js and the history rows in activity-history.js — and
 * both word it through here, so a hide reads the same wherever it appears.
 *
 * Pure by construction: no DOM, no fetch, no module state. Callers own the
 * rendering, and every agent-supplied string they get back goes in as a text
 * node (createElement + textContent, never innerHTML).
 */

/** @typedef {import('./panel-manager.js').AgentActivityEvent} AgentActivityFrame */

/**
 * The `type` discriminator an agent_activity SSE frame carries. Spelled once
 * here so the session page's forwarder, panel-sse's dispatcher and the panel
 * frames it synthesizes cannot drift apart on a rename; the AgentActivityEvent
 * typedef in panel-manager.js derives its literal from this constant too.
 */
export const AGENT_ACTIVITY_FRAME = 'agent_activity';

/**
 * The tool name the panel routes mirror an agent arrange under. Its subject is
 * the workspace itself rather than a single panel, so it is worded apart from
 * the PANEL_VERBS table — and the strip keys its burst coalescing on it.
 */
export const ARRANGE_TOOL = 'arrange_workspace';

/**
 * The CANOPY tool the panel proxy mirrors as one history row per call (see
 * routes/workspace_activity.py). Its frame names the batch the agent sent and
 * the status the tool returned, under `target.workspace`.
 */
export const WORKSPACE_TOOL = 'set_workspace';

/**
 * @typedef {object} WorkspaceCommandRow
 * @property {string} cmd
 * @property {string} [key] the key, ref, tool or group id the command names
 * @property {{ n: number, entry: string, show?: string }} [record] the logged
 *   view an open_tool opens: the record's number, the logbook entry, and
 *   whether it is shown with live or recorded data
 */

/**
 * @typedef {object} WorkspaceBatchRow
 * @property {WorkspaceCommandRow[]} [commands] the commands as sent
 * @property {number} [more] how many commands past the listed ones
 * @property {string} [status] done | pending | refused as returned, or the
 *   proxy's own error | unanswered
 * @property {string} [reason] why a batch was refused
 */

/**
 * One command: its verb, what it names, and the logged view it opens.
 * @param {WorkspaceCommandRow} command
 * @returns {string}
 */
function formatCommand({ cmd, key, record }) {
  const verb = String(cmd).replaceAll('_', ' ');
  const named = key ? `${verb} ${key}` : verb;
  if (!record) return named;
  const opened = `${named} from record ${record.n} of entry ${record.entry}`;
  return record.show ? `${opened} with ${record.show} data` : opened;
}

/**
 * Subject of a set_workspace row: the commands, then the returned status.
 * `close_others` reads "close others"; a refused batch names its reason.
 * @param {WorkspaceBatchRow | undefined} batch
 * @returns {string}
 */
function formatWorkspaceBatch(batch) {
  const commands = (batch?.commands ?? []).map(formatCommand);
  if (batch?.more) commands.push(`+${batch.more} more`);
  const listed = commands.length ? commands.join(', ') : 'a batch';
  const status = batch?.status || 'unanswered';
  const outcome = batch?.reason ? `${status}: ${batch.reason}` : status;
  return `${listed} (${outcome})`;
}

/**
 * The CANOPY tool whose reads of the operator's window the panel proxy mirrors
 * as one history row each (see routes/workspace_activity.py). Headless reads
 * and pages of a held capture add no row. Its frame names the screen or tool
 * read, or why it could not be, under `target.record`.
 */
export const RECORD_TOOL = 'get_screen_record';

/**
 * @typedef {object} WindowReadRow
 * @property {string} [status] read | unavailable as returned, or the proxy's
 *   own error | unanswered
 * @property {string} [reason] why the window could not be read (no_window,
 *   not_a_screen, ...)
 * @property {{ category?: string, id?: string, title?: string }} [screen]
 *   the screen read, as far as the record's header named it
 * @property {{ id?: string, title?: string }} [tool] the tool read, likewise
 * @property {string} [mode] what the tool showed: live | paused | recorded
 */

/**
 * A name by title and ref, or by the one of them there is.
 * @param {string | undefined} title
 * @param {string | undefined} ref
 * @returns {string}
 */
function titled(title, ref) {
  return title && ref ? `${title} (${ref})` : title || ref || '';
}

/**
 * Subject of a get_screen_record row: the screen or tool read, by title and
 * ref, and that a tool showed recorded data; or "the open screen" with the
 * outcome when there was no record.
 * @param {WindowReadRow | undefined} read
 * @returns {string}
 */
function formatWindowRead(read) {
  const status = read?.status || 'unanswered';
  if (status === 'read') {
    const { screen, tool, mode } = read ?? {};
    if (tool) {
      const name = titled(tool.title, tool.id) || 'the open tool';
      return mode === 'recorded' ? `${name}, recorded data` : name;
    }
    const ref = screen?.id && screen.category ? `${screen.category}/${screen.id}` : screen?.id;
    return titled(screen?.title, ref) || 'the open screen';
  }
  const outcome = read?.reason ? `${status}: ${read.reason}` : status;
  return `the open screen (${outcome})`;
}

/**
 * Verb per panel action, keyed on the synthetic tool names the panel routes
 * record for agent-origin gestures (see routes/panels.py).
 * @type {Record<string, string>}
 */
const PANEL_VERBS = {
  remove_panel_from_rail: 'agent removed',
  add_panel_to_rail: 'agent made available',
  open_panel: 'agent opened',
  open_panel_set: 'agent opened',
  drop_panel: 'agent moved',
  close_panel: 'agent closed',
  register_panel: 'agent added',
};

/**
 * Human-readable two-part label for a frame. The subject carries the
 * agent-supplied string and is rendered as a text node by the caller.
 * @param {AgentActivityFrame} frame
 * @param {{ labelOf?: (id: string) => string, count?: number }} [opts]
 *   `labelOf` resolves a panel id to its catalog label; without it (or for an
 *   id the catalog does not know) the raw id is shown. `count` is how many
 *   coalesced arrange frames this one line stands for.
 * @returns {{ verb: string, subject: string }}
 */
export function formatActivity(frame, opts = {}) {
  const t = frame.target;
  /** Catalog label for a panel id, falling back to the id, then the tool.
   *  @param {string | undefined} id @returns {string} */
  const label = (id) => (id ? opts.labelOf?.(id) || id : frame.tool);
  switch (t.kind) {
    case 'channel':
      // Neutral on purpose: a channel detail is the display/channel the tool
      // was ASKED to drive, never a read-back of what the machine confirmed.
      return { verb: 'agent wrote', subject: t.detail || frame.tool };
    case 'run':
      return t.detail
        ? { verb: 'agent launched run', subject: t.detail }
        : { verb: 'agent launched a run', subject: '' };
    case 'artifact':
      return { verb: 'agent focused', subject: t.detail || 'an artifact' };
    case 'config':
      return { verb: 'agent changed config', subject: t.detail || frame.tool };
    case 'ui':
      return { verb: 'agent moved window', subject: t.detail || frame.tool };
    case 'review':
      return { verb: 'code review', subject: t.detail || frame.tool };
    case 'panel': {
      if (frame.tool === ARRANGE_TOOL) {
        // A lone arrange row (in history, or the first frame of a burst) has
        // no count to report; only a coalesced run names how many tiles moved.
        const n = opts.count ?? 1;
        return { verb: 'agent arranged', subject: n > 1 ? `workspace (${n} tiles)` : 'workspace' };
      }
      if (frame.tool === WORKSPACE_TOOL) {
        // The batch rides beside the shared target fields, so it is read
        // through a widened view rather than the broadcast typedef.
        const view = /** @type {{ workspace?: WorkspaceBatchRow }} */ (/** @type {unknown} */ (t));
        return {
          verb: `agent sent ${label(t.panel || 'canopy')}`,
          subject: formatWorkspaceBatch(view.workspace),
        };
      }
      if (frame.tool === RECORD_TOOL) {
        const view = /** @type {{ record?: WindowReadRow }} */ (/** @type {unknown} */ (t));
        return {
          verb: `agent read ${label(t.panel || 'canopy')}`,
          subject: formatWindowRead(view.record),
        };
      }
      const verb = PANEL_VERBS[frame.tool];
      if (verb) return { verb, subject: label(t.panel) };
      if (frame.tool === 'NotebookEdit') {
        return { verb: 'agent edited', subject: t.detail || label(t.panel) };
      }
      // Generic fallback: a panel-kind frame from some other tool.
      return { verb: 'agent touched', subject: t.panel || frame.tool };
    }
    default:
      // Unknown future kind from a newer server — still show something.
      return { verb: 'agent activity', subject: frame.tool };
  }
}

/**
 * Coarse "how long ago" label for a frame's server timestamp.
 *
 * Deliberately coarse: history rows answer "what has the agent been doing",
 * not "at exactly which instant". A missing ts (older server, or a frame
 * synthesised client-side) yields an empty string, which the caller skips.
 * Browser and server clocks can disagree by a little, so any non-positive
 * age reads as "just now" rather than a negative number.
 * @param {number | undefined} ts epoch seconds, as the server stamps them
 * @param {number} nowMs current wall clock in ms (Date.now())
 * @returns {string}
 */
export function formatRelativeTime(ts, nowMs) {
  if (typeof ts !== 'number' || !Number.isFinite(ts)) return '';
  const secs = Math.round(nowMs / 1000 - ts);
  if (secs < 1) return 'just now';
  if (secs < 60) return `${secs}s ago`;
  const mins = Math.floor(secs / 60);
  if (mins < 60) return `${mins}m ago`;
  const hours = Math.floor(mins / 60);
  if (hours < 24) return `${hours}h ago`;
  return `${Math.floor(hours / 24)}d ago`;
}
