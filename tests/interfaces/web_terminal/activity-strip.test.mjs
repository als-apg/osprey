// @ts-check
/**
 * Unit tests for activity-strip.js — the slim host-chrome zone showing the
 * most recent agent action. Frames are injected by calling the strip's
 * handleActivity directly (the same seam panel-manager's SSE dispatch drives
 * via setActivityStripHandler); the active panel is stubbed through the
 * injectable getActivePanel dependency. Covers:
 *
 *   - channel frames render the channel list and auto-clear on the timeout
 *   - coalescing: newer frames (same or different target) replace the single
 *     visible entry and reset the timer (latest wins)
 *   - suppression: artifact frames while 'artifacts' is active, run frames
 *     while 'bluesky' is active, panel-kind frames while their own panel is
 *     active — all suppressed; shown otherwise; channel frames and a panel
 *     frame naming no panel never suppressed; and a suppressed frame never
 *     disturbs an already-visible entry or its timer
 *   - agent-supplied strings land as text nodes only (no element injection)
 *   - unknown kinds render the generic "agent activity" + tool fallback
 *   - the click-to-expand history popover, read through the real buffer reader
 *     against a stubbed fetch: fetch on open, newest-first rows,
 *     live frames prepended while open, Escape / outside-click close,
 *     aria-expanded on the trigger, and the live slot behaving as before
 *
 *   npx vitest run tests/interfaces/web_terminal/activity-strip.test.mjs
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

// The history popover reads the server's buffer through the real reader,
// answered here from `vi.hoisted`, which runs before the static imports are
// evaluated. `recent` is the buffer a test serves: its events, whether the
// read fails, a pending read a test settles by hand, and the limits every
// read asked for. Any other URL is a dependency this file has not declared,
// and fails loudly.
const { recent } = vi.hoisted(() => {
  const recent = {
    /** @type {any[]} */ events: [],
    fail: false,
    /** @type {Promise<any[]> | null} */ pending: null,
    /** @type {number[]} */ limits: [],
  };
  vi.stubGlobal(
    'fetch',
    vi.fn(async (/** @type {string} */ url) => {
      const history = /^\/api\/agent-activity\/recent\?limit=(\d+)$/.exec(url);
      if (history) {
        recent.limits.push(Number(history[1]));
        if (recent.fail) throw new Error('offline');
        const events = recent.pending ? await recent.pending : recent.events;
        return { ok: true, status: 200, json: async () => ({ events: [...events] }) };
      }
      throw new Error(`unstubbed fetch: ${url}`);
    })
  );
  return { recent };
});

import {
  createActivityStrip,
  ACTIVITY_CLEAR_MS,
} from '../../../src/osprey/interfaces/web_terminal/static/js/activity-strip.js';
import {
  formatActivity,
  formatRelativeTime,
  WORKSPACE_TOOL,
} from '../../../src/osprey/interfaces/web_terminal/static/js/activity-format.js';
import { HISTORY_LIMIT } from '../../../src/osprey/interfaces/web_terminal/static/js/activity-history.js';

/** @typedef {import('../../../src/osprey/interfaces/web_terminal/static/js/panel-manager.js').AgentActivityEvent} AgentActivityFrame */

/**
 * Build an agent_activity frame as broadcast by the server (optional keys
 * omitted when absent, per the SSE contract).
 * @param {AgentActivityFrame['target']} target
 * @param {string} [tool]
 * @returns {AgentActivityFrame}
 */
function frame(target, tool = 'write_channel') {
  return { type: 'agent_activity', tool, target, ts: 1234 };
}

/** @type {HTMLElement} */
let mount;
/** @type {string | null} */
let activePanel;
/** Every strip built in a test, so afterEach can unhook its document listeners. */
/** @type {ReturnType<typeof createActivityStrip>[] } */
let strips;

/**
 * Stand-in for panel-manager's catalog lookup: known ids resolve to their
 * human label, everything else falls back to the raw id (as the real one does).
 * @param {string} id
 */
function labelOf(id) {
  return { lattice: 'Lattice', ariel: 'ARIEL', artifacts: 'Artifacts' }[id] ?? id;
}

/** A strip over the test's mount, active panel and catalog labels. */
function makeStrip() {
  const strip = createActivityStrip({ mount, getActivePanel: () => activePanel, labelOf });
  strips.push(strip);
  return strip;
}

/** The body-level popover, or null when it is closed. */
function popover() {
  return /** @type {HTMLElement | null} */ (document.querySelector('.activity-history-popover'));
}

/** Visible history rows, top to bottom. */
function rowTexts() {
  return [...document.querySelectorAll('.activity-history-row')].map((r) => r.textContent);
}

/** Let an in-flight fetch settle while fake timers are installed. */
function flush() {
  return vi.advanceTimersByTimeAsync(0);
}

beforeEach(() => {
  vi.useFakeTimers();
  document.body.innerHTML = '<div id="strip"></div>';
  mount = /** @type {HTMLElement} */ (document.getElementById('strip'));
  activePanel = null;
  strips = [];
  recent.events = [];
  recent.fail = false;
  recent.pending = null;
  recent.limits.length = 0;
});

afterEach(() => {
  // Close first: an open popover leaves capture-phase listeners on the shared
  // document, which would outlive innerHTML = '' and leak into the next test.
  for (const strip of strips) strip.closeHistory();
  vi.useRealTimers();
  document.body.innerHTML = '';
});

describe('channel frames: render + auto-clear', () => {
  test('entry text contains the channels and clears after ACTIVITY_CLEAR_MS', () => {
    const strip = makeStrip();
    strip.handleActivity(frame({ kind: 'channel', detail: 'SR01:HCM1:SP' }));

    expect(mount.textContent).toContain('agent wrote');
    expect(mount.textContent).toContain('SR01:HCM1:SP');

    vi.advanceTimersByTime(ACTIVITY_CLEAR_MS - 1);
    expect(mount.textContent).toContain('SR01:HCM1:SP');
    vi.advanceTimersByTime(1);
    expect(mount.textContent).toBe('');
    expect(mount.children.length).toBe(0);
  });
});

describe('coalescing: single slot, latest wins', () => {
  test('newer frame for the same target replaces the entry and resets the timer', () => {
    const strip = makeStrip();
    strip.handleActivity(frame({ kind: 'channel', detail: 'SR01:HCM1:SP' }));
    vi.advanceTimersByTime(ACTIVITY_CLEAR_MS - 2000);

    // Same target again — entry stays, timer restarts from now.
    strip.handleActivity(frame({ kind: 'channel', detail: 'SR01:HCM1:SP' }));
    expect(mount.querySelectorAll('.activity-strip-entry').length).toBe(1);

    // Past the ORIGINAL deadline but within the reset one: still visible.
    vi.advanceTimersByTime(ACTIVITY_CLEAR_MS - 2000);
    expect(mount.textContent).toContain('SR01:HCM1:SP');

    vi.advanceTimersByTime(2000);
    expect(mount.textContent).toBe('');
  });

  test('newer frame for a different target replaces the entry (latest wins)', () => {
    const strip = makeStrip();
    strip.handleActivity(frame({ kind: 'channel', detail: 'SR01:HCM1:SP' }));
    strip.handleActivity(frame({ kind: 'run', detail: 'orm-42' }, 'run_plan'));

    expect(mount.querySelectorAll('.activity-strip-entry').length).toBe(1);
    expect(mount.textContent).toContain('agent launched run');
    expect(mount.textContent).toContain('orm-42');
    expect(mount.textContent).not.toContain('SR01:HCM1:SP');
  });
});

describe('suppression: active panel self-signals', () => {
  test('artifact frame while artifacts panel is active is suppressed, shown otherwise', () => {
    activePanel = 'artifacts';
    const strip = makeStrip();
    const f = frame({ kind: 'artifact', detail: 'orbit-plot.png' }, 'focus_artifact');
    strip.handleActivity(f);
    expect(mount.children.length).toBe(0);
    expect(mount.textContent).toBe('');

    activePanel = 'lattice';
    strip.handleActivity(f);
    expect(mount.textContent).toContain('agent focused');
    expect(mount.textContent).toContain('orbit-plot.png');
  });

  test('run frame while the bluesky panel is active is suppressed, shown otherwise', () => {
    activePanel = 'bluesky';
    const strip = makeStrip();
    strip.handleActivity(frame({ kind: 'run', detail: 'grid-7' }, 'run_plan'));
    expect(mount.children.length).toBe(0);

    activePanel = 'artifacts';
    strip.handleActivity(frame({ kind: 'run', detail: 'grid-7' }, 'run_plan'));
    expect(mount.textContent).toContain('grid-7');
  });

  test('suppressed frame leaves an already-visible entry and its timer intact', () => {
    const strip = makeStrip();
    strip.handleActivity(frame({ kind: 'channel', detail: 'SR01:HCM1:SP' }));
    vi.advanceTimersByTime(ACTIVITY_CLEAR_MS - 2000);

    // A suppressed frame must neither replace the entry nor reset its clock.
    activePanel = 'artifacts';
    strip.handleActivity(frame({ kind: 'artifact', detail: 'orbit-plot.png' }, 'focus_artifact'));
    expect(mount.textContent).toContain('SR01:HCM1:SP');
    expect(mount.textContent).not.toContain('orbit-plot.png');

    // The original deadline still stands: the entry clears exactly on it.
    vi.advanceTimersByTime(1999);
    expect(mount.textContent).toContain('SR01:HCM1:SP');
    vi.advanceTimersByTime(1);
    expect(mount.textContent).toBe('');
  });

  test('panel-kind frame while that panel is active is suppressed, shown otherwise', () => {
    activePanel = 'lattice';
    const strip = makeStrip();
    strip.handleActivity(frame({ kind: 'panel', panel: 'lattice' }, 'open_panel'));
    expect(mount.children.length).toBe(0);

    activePanel = 'artifacts';
    strip.handleActivity(frame({ kind: 'panel', panel: 'lattice' }, 'open_panel'));
    expect(mount.textContent).toContain('Lattice');
  });

  test.each([
    [
      'a channel frame, whatever is active',
      { kind: 'channel', detail: 'SR01:HCM1:SP' },
      'artifacts',
    ],
    [
      'an artifact frame with no panel active',
      { kind: 'artifact', detail: 'orbit-plot.png' },
      null,
    ],
    ['a panel frame that names no panel', { kind: 'panel' }, 'lattice'],
  ])('%s is never suppressed', (_name, target, active) => {
    activePanel = active;
    const strip = makeStrip();
    strip.handleActivity(frame(/** @type {any} */ (target), 'some_tool'));
    expect(mount.querySelectorAll('.activity-strip-entry').length).toBe(1);
  });
});

describe('agent strings are text nodes only', () => {
  test('markup in detail appears as literal text, no element is created', () => {
    const strip = makeStrip();
    const payload = '<img src=x onerror=alert(1)>';
    strip.handleActivity(frame({ kind: 'channel', detail: payload }));

    expect(mount.querySelector('img')).toBeNull();
    expect(mount.textContent).toContain(payload);
  });
});

describe('unknown target kinds', () => {
  test('an unrecognized kind renders the generic "agent activity" + tool fallback', () => {
    const strip = makeStrip();
    strip.handleActivity(
      frame(/** @type {any} */ ({ kind: 'hologram', detail: 'ignored' }), 'future_tool')
    );

    expect(mount.textContent).toContain('agent activity');
    expect(mount.textContent).toContain('future_tool');
  });
});

describe('config and ui kinds', () => {
  test('a config frame reads as a config change', () => {
    const strip = makeStrip();
    strip.handleActivity(frame({ kind: 'config', detail: 'orbit.correctors' }, 'patch_setup'));

    expect(mount.textContent).toContain('agent changed config');
    expect(mount.textContent).toContain('orbit.correctors');
  });

  test('a ui frame reads as a window move', () => {
    const strip = makeStrip();
    strip.handleActivity(frame({ kind: 'ui', detail: 'lattice → right' }, 'manage_window'));

    expect(mount.textContent).toContain('agent moved window');
    expect(mount.textContent).toContain('lattice → right');
  });

  test('a detail-less config or ui frame names the tool instead', () => {
    expect(formatActivity(frame({ kind: 'config' }, 'patch_setup'))).toEqual({
      verb: 'agent changed config',
      subject: 'patch_setup',
    });
    expect(formatActivity(frame({ kind: 'ui' }, 'manage_window'))).toEqual({
      verb: 'agent moved window',
      subject: 'manage_window',
    });
  });
});

describe('review kind', () => {
  test('a review frame reads as a code review of the notice text', () => {
    const strip = makeStrip();
    strip.handleActivity(frame({ kind: 'review', detail: 'blocked: writes to /etc' }, 'execute'));

    expect(mount.querySelector('.activity-strip-verb')?.textContent).toBe('code review');
    expect(mount.querySelector('.activity-strip-subject')?.textContent).toBe(
      'blocked: writes to /etc'
    );
  });

  test('a review frame names neither a write nor a launched run', () => {
    expect(formatActivity(frame({ kind: 'review', detail: 'passed' }, 'execute'))).toEqual({
      verb: 'code review',
      subject: 'passed',
    });
  });

  test('a detail-less review frame names the tool instead', () => {
    expect(formatActivity(frame({ kind: 'review' }, 'execute'))).toEqual({
      verb: 'code review',
      subject: 'execute',
    });
  });

  test('an unknown kind still falls through to the generic branch', () => {
    expect(
      formatActivity(frame(/** @type {any} */ ({ kind: 'reviews', detail: 'ignored' }), 'execute'))
    ).toEqual({ verb: 'agent activity', subject: 'execute' });
  });
});

describe('panel action verbs', () => {
  /** @type {[string, string][]} tool → verb */
  const cases = [
    ['remove_panel_from_rail', 'agent removed'],
    ['add_panel_to_rail', 'agent made available'],
    ['open_panel', 'agent opened'],
    ['open_panel_set', 'agent opened'],
    ['drop_panel', 'agent moved'],
    ['close_panel', 'agent closed'],
    ['register_panel', 'agent added'],
  ];

  for (const [tool, verb] of cases) {
    test(`${tool} reads "${verb} <label>"`, () => {
      const strip = makeStrip();
      strip.handleActivity(frame({ kind: 'panel', panel: 'lattice' }, tool));

      expect(mount.textContent).toContain(verb);
      // The catalog label, not the panel id the frame carries.
      expect(mount.textContent).toContain('Lattice');
      expect(mount.textContent).not.toContain('lattice');
    });
  }

  // The tab release's two close verbs are one now (close_panel): a frame
  // still carrying an old name reads like any panel tool the strip does not
  // know.
  for (const tool of ['close_panel_tab', 'close_panel_tile']) {
    test(`the retired ${tool} has no verb of its own`, () => {
      const strip = makeStrip();
      strip.handleActivity(frame({ kind: 'panel', panel: 'lattice' }, tool));

      expect(mount.textContent).toContain('agent touched');
      expect(mount.textContent).not.toContain('agent closed');
    });
  }

  test('an id the catalog does not know falls back to the raw id', () => {
    const strip = makeStrip();
    strip.handleActivity(frame({ kind: 'panel', panel: 'my-custom-panel' }, 'open_panel'));

    expect(mount.textContent).toContain('agent opened');
    expect(mount.textContent).toContain('my-custom-panel');
  });

  test('a panel frame from some other tool keeps the generic fallback', () => {
    const strip = makeStrip();
    strip.handleActivity(frame({ kind: 'panel', panel: 'ariel' }, 'some_future_tool'));

    expect(mount.textContent).toContain('agent touched');
  });

  test('NotebookEdit with a detail reads "agent edited <notebook>"', () => {
    const strip = makeStrip();
    strip.handleActivity(
      frame({ kind: 'panel', panel: 'jupyter', detail: 'getting-started.ipynb' }, 'NotebookEdit')
    );

    expect(mount.textContent).toContain('agent edited');
    expect(mount.textContent).toContain('getting-started.ipynb');
  });

  test('NotebookEdit with no detail falls back to the panel label', () => {
    const strip = makeStrip();
    strip.handleActivity(frame({ kind: 'panel', panel: 'jupyter' }, 'NotebookEdit'));

    expect(mount.textContent).toContain('agent edited');
    expect(mount.textContent).toContain('jupyter');
    expect(mount.textContent).not.toContain('agent touched');
  });
});

describe('arrange coalescing', () => {
  /** @param {string} panel */
  const arrange = (panel) => frame({ kind: 'panel', panel }, 'arrange_workspace');

  test('a lone arrange names the workspace without a tile count', () => {
    const strip = makeStrip();
    strip.handleActivity(arrange('lattice'));

    expect(mount.textContent).toContain('agent arranged');
    expect(mount.textContent).toContain('workspace');
    expect(mount.textContent).not.toContain('tiles');
  });

  test('a burst of arrange frames collapses into one line naming the tile count', () => {
    const strip = makeStrip();
    strip.handleActivity(arrange('lattice'));
    strip.handleActivity(arrange('ariel'));
    strip.handleActivity(arrange('artifacts'));

    expect(mount.querySelectorAll('.activity-strip-entry').length).toBe(1);
    expect(mount.textContent).toContain('agent arranged');
    expect(mount.textContent).toContain('workspace (3 tiles)');
    // The individual tiles are never named — the burst is one action.
    expect(mount.textContent).not.toContain('Lattice');
  });

  test('any other frame ends the run, and the next arrange starts over at one', () => {
    const strip = makeStrip();
    strip.handleActivity(arrange('lattice'));
    strip.handleActivity(arrange('ariel'));
    strip.handleActivity(frame({ kind: 'channel', detail: 'SR01:HCM1:SP' }));
    strip.handleActivity(arrange('lattice'));

    expect(mount.textContent).toContain('workspace');
    expect(mount.textContent).not.toContain('tiles');
  });

  test('the auto-clear ends the run too — a later arrange is not still counting', () => {
    const strip = makeStrip();
    strip.handleActivity(arrange('lattice'));
    strip.handleActivity(arrange('ariel'));
    vi.advanceTimersByTime(ACTIVITY_CLEAR_MS);

    strip.handleActivity(arrange('lattice'));
    expect(mount.textContent).not.toContain('tiles');
  });
});

// ---- History popover ----

/**
 * A history frame stamped `agoSecs` seconds before now, matching the server's
 * float-epoch-seconds `ts`.
 * @param {AgentActivityFrame['target']} target
 * @param {number} agoSecs
 * @param {string} [tool]
 * @returns {AgentActivityFrame}
 */
function pastFrame(target, agoSecs, tool = 'write_channel') {
  return { type: 'agent_activity', tool, target, ts: Date.now() / 1000 - agoSecs };
}

/**
 * Serve `events` from the server buffer; returns the limits the reads asked for.
 * @param {AgentActivityFrame[]} events
 */
function serveHistory(events) {
  recent.events = events;
  return { calls: recent.limits };
}

describe('history popover: open, fetch, render', () => {
  test('opening fetches the server buffer and renders rows newest first', async () => {
    const { calls } = serveHistory([
      pastFrame({ kind: 'channel', detail: 'SR01:HCM1:SP' }, 5),
      pastFrame({ kind: 'run', detail: 'orm-42' }, 120, 'run_plan'),
    ]);
    const strip = makeStrip();

    expect(popover()).toBeNull();
    await strip.openHistory();

    expect(calls).toEqual([HISTORY_LIMIT]);
    const rows = rowTexts();
    expect(rows.length).toBe(2);
    // Endpoint order is preserved: index 0 is the most recent action.
    expect(rows[0]).toContain('SR01:HCM1:SP');
    expect(rows[0]).toContain('5s ago');
    expect(rows[1]).toContain('orm-42');
    expect(rows[1]).toContain('2m ago');
  });

  test('history rows are worded by the same verbs and labels as the live line', async () => {
    serveHistory([
      pastFrame({ kind: 'panel', panel: 'lattice' }, 3, 'close_panel'),
      pastFrame({ kind: 'panel', panel: 'ariel' }, 9, 'arrange_workspace'),
    ]);
    const strip = makeStrip();
    await strip.openHistory();

    const rows = rowTexts();
    expect(rows[0]).toContain('agent closed');
    expect(rows[0]).toContain('Lattice');
    // A history row stands alone: no live burst to count, so no tile count.
    expect(rows[1]).toContain('agent arranged');
    expect(rows[1]).toContain('workspace');
    expect(rows[1]).not.toContain('tiles');
  });

  test('an empty buffer renders a message, not a bare empty list', async () => {
    serveHistory([]);
    const strip = makeStrip();
    await strip.openHistory();

    expect(rowTexts().length).toBe(0);
    expect(popover()?.textContent).toContain('No recent agent activity');
  });

  test('a failing fetch says so instead of showing an empty history', async () => {
    recent.fail = true;
    const strip = makeStrip();
    await strip.openHistory();

    expect(popover()?.textContent).toContain('Could not load recent activity');
  });

  test('reopening refetches — the server buffer is the only source of history', async () => {
    const { calls } = serveHistory([pastFrame({ kind: 'channel', detail: 'SR01:HCM1:SP' }, 1)]);
    const strip = makeStrip();

    await strip.openHistory();
    strip.closeHistory();
    await strip.openHistory();

    expect(calls).toEqual([HISTORY_LIMIT, HISTORY_LIMIT]);
    expect(rowTexts().length).toBe(1);
  });

  test('a fetch that resolves after close does not resurrect the popover', async () => {
    /** @type {(events: AgentActivityFrame[]) => void} */
    let resolve = () => {};
    recent.pending = new Promise((r) => {
      resolve = r;
    });
    const strip = makeStrip();

    const opening = strip.openHistory();
    strip.closeHistory();
    resolve([pastFrame({ kind: 'channel', detail: 'SR01:HCM1:SP' }, 1)]);
    await opening;

    expect(popover()).toBeNull();
    expect(strip.isHistoryOpen()).toBe(false);
  });

  test('rows never exceed HISTORY_LIMIT, however much the server returns', async () => {
    const many = Array.from({ length: HISTORY_LIMIT + 10 }, (_, i) =>
      pastFrame({ kind: 'channel', detail: `SR01:HCM${i}:SP` }, i)
    );
    serveHistory(many);
    const strip = makeStrip();
    await strip.openHistory();

    expect(rowTexts().length).toBe(HISTORY_LIMIT);
  });
});

describe('history popover: agent strings are text nodes only', () => {
  test('markup in a history row lands as literal text, no element is created', async () => {
    const payload = '<img src=x onerror=alert(1)>';
    serveHistory([pastFrame({ kind: 'channel', detail: payload }, 2)]);
    const strip = makeStrip();
    await strip.openHistory();

    expect(popover()?.querySelector('img')).toBeNull();
    expect(popover()?.textContent).toContain(payload);
  });
});

describe('history popover: live frames while open', () => {
  test('a frame arriving while open is prepended above the fetched rows', async () => {
    serveHistory([pastFrame({ kind: 'run', detail: 'orm-42' }, 60, 'run_plan')]);
    const strip = makeStrip();
    await strip.openHistory();
    expect(rowTexts().length).toBe(1);

    strip.handleActivity(pastFrame({ kind: 'channel', detail: 'SR01:HCM1:SP' }, 0));

    const rows = rowTexts();
    expect(rows.length).toBe(2);
    expect(rows[0]).toContain('SR01:HCM1:SP');
    expect(rows[1]).toContain('orm-42');
  });

  test('the first live frame replaces the empty-history message', async () => {
    serveHistory([]);
    const strip = makeStrip();
    await strip.openHistory();
    expect(popover()?.textContent).toContain('No recent agent activity');

    strip.handleActivity(pastFrame({ kind: 'channel', detail: 'SR01:HCM1:SP' }, 0));

    expect(popover()?.textContent).not.toContain('No recent agent activity');
    expect(rowTexts().length).toBe(1);
  });

  test('a SUPPRESSED frame is still recorded in the history, as the server buffer records it', async () => {
    activePanel = 'artifacts';
    serveHistory([]);
    const strip = makeStrip();
    await strip.openHistory();

    strip.handleActivity(
      pastFrame({ kind: 'artifact', detail: 'orbit-plot.png' }, 0, 'focus_artifact')
    );

    // Suppression governs the live line only — the strip stays silent...
    expect(mount.querySelectorAll('.activity-strip-entry').length).toBe(0);
    // ...while history still shows what the agent did.
    expect(rowTexts()[0]).toContain('orbit-plot.png');
  });

  test('a malformed frame is ignored by the history as well as the live line', async () => {
    serveHistory([]);
    const strip = makeStrip();
    await strip.openHistory();

    strip.handleActivity(/** @type {any} */ ({ type: 'agent_activity', tool: 'x' }));

    expect(rowTexts().length).toBe(0);
  });

  test('frames arriving while CLOSED are not tracked client-side', async () => {
    const strip = makeStrip();

    strip.handleActivity(frame({ kind: 'channel', detail: 'SR01:HCM1:SP' }));
    await strip.openHistory();

    // No client-side buffer: what the popover shows is exactly what the server
    // returned, which the stub says is nothing.
    expect(rowTexts().length).toBe(0);
  });
});

describe('history popover: live single-slot behavior is unchanged', () => {
  test('with the popover open, the strip still shows one entry and auto-clears', async () => {
    serveHistory([]);
    const strip = makeStrip();
    await strip.openHistory();

    strip.handleActivity(frame({ kind: 'channel', detail: 'SR01:HCM1:SP' }));
    strip.handleActivity(frame({ kind: 'run', detail: 'orm-42' }, 'run_plan'));

    expect(mount.querySelectorAll('.activity-strip-entry').length).toBe(1);
    expect(mount.textContent).toContain('orm-42');
    expect(mount.textContent).not.toContain('SR01:HCM1:SP');

    vi.advanceTimersByTime(ACTIVITY_CLEAR_MS);
    expect(mount.textContent).toBe('');

    // The live line clearing must not touch the history the popover shows.
    expect(rowTexts().length).toBe(2);
  });
});

describe('history popover: trigger and close affordances', () => {
  test('clicking the strip toggles the popover and aria-expanded', async () => {
    serveHistory([]);
    const strip = makeStrip();
    expect(mount.getAttribute('aria-expanded')).toBe('false');

    mount.click();
    await flush();
    expect(strip.isHistoryOpen()).toBe(true);
    expect(popover()).not.toBeNull();
    expect(mount.getAttribute('aria-expanded')).toBe('true');

    mount.click();
    await flush();
    expect(strip.isHistoryOpen()).toBe(false);
    expect(popover()).toBeNull();
    expect(mount.getAttribute('aria-expanded')).toBe('false');
  });

  test('Enter on the focused strip opens it (keyboard parity with the click)', async () => {
    serveHistory([]);
    const strip = makeStrip();

    mount.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
    await flush();

    expect(strip.isHistoryOpen()).toBe(true);
  });

  test('Escape closes and returns focus to the strip', async () => {
    serveHistory([]);
    const strip = makeStrip();
    await strip.openHistory();

    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));

    expect(strip.isHistoryOpen()).toBe(false);
    expect(popover()).toBeNull();
    expect(mount.getAttribute('aria-expanded')).toBe('false');
    expect(document.activeElement).toBe(mount);
  });

  test('a click outside closes; a click inside the popover does not', async () => {
    serveHistory([pastFrame({ kind: 'channel', detail: 'SR01:HCM1:SP' }, 1)]);
    const strip = makeStrip();
    await strip.openHistory();

    // Inside the popover: stays open (a row is selectable text, not a dismiss).
    const row = /** @type {HTMLElement} */ (document.querySelector('.activity-history-row'));
    row.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    expect(strip.isHistoryOpen()).toBe(true);

    document.body.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    expect(strip.isHistoryOpen()).toBe(false);
    expect(popover()).toBeNull();
  });
});

describe('formatRelativeTime', () => {
  const now = 1_765_432_100_000; // ms

  test('coarsens seconds through days', () => {
    expect(formatRelativeTime(now / 1000 - 5, now)).toBe('5s ago');
    expect(formatRelativeTime(now / 1000 - 59, now)).toBe('59s ago');
    expect(formatRelativeTime(now / 1000 - 60, now)).toBe('1m ago');
    expect(formatRelativeTime(now / 1000 - 3599, now)).toBe('59m ago');
    expect(formatRelativeTime(now / 1000 - 3600, now)).toBe('1h ago');
    expect(formatRelativeTime(now / 1000 - 86_400, now)).toBe('1d ago');
  });

  test('a just-now or clock-skewed future stamp never reads as negative', () => {
    expect(formatRelativeTime(now / 1000, now)).toBe('just now');
    expect(formatRelativeTime(now / 1000 + 30, now)).toBe('just now');
  });

  test('a missing or non-numeric ts yields no label at all', () => {
    expect(formatRelativeTime(undefined, now)).toBe('');
    expect(formatRelativeTime(/** @type {any} */ ('nope'), now)).toBe('');
    expect(formatRelativeTime(NaN, now)).toBe('');
  });
});

describe('empty-strip focusability', () => {
  // The strip is the trigger for a history that lives on the SERVER, fetched
  // when the popover opens. An empty live line therefore says nothing about
  // whether there is history to show — after any reload the buffer is full and
  // the line is empty — so the trigger stays operable regardless. The floating
  // variant's empty-state invisibility is solved in activity-strip.css, which
  // reveals the strip on focus rather than removing the way in.

  test('a strip with nothing to show is still a tab stop', () => {
    makeStrip();
    expect(mount.getAttribute('tabindex')).toBe('0');
  });

  /** @type {[string, (strip: ReturnType<typeof makeStrip>) => Promise<void>][]} */
  const OPERATIONS = [
    ['showing a frame', async () => {}],
    // The state a reloaded page starts in: nothing live, history on the server.
    [
      'the auto-clear timeout',
      async () => {
        await vi.advanceTimersByTimeAsync(ACTIVITY_CLEAR_MS);
        expect(mount.textContent).toBe('');
      },
    ],
    [
      'an explicit clear()',
      async (strip) => {
        strip.clear();
        await flush();
      },
    ],
    [
      'an open/close over an emptied strip',
      async (strip) => {
        await strip.openHistory();
        await vi.advanceTimersByTimeAsync(ACTIVITY_CLEAR_MS);
        expect(mount.textContent).toBe('');
        expect(mount.getAttribute('tabindex')).toBe('0');
        strip.closeHistory();
        await flush();
      },
    ],
  ];

  test.each(OPERATIONS)('%s keeps the tab stop', async (_name, operate) => {
    const strip = makeStrip();
    strip.handleActivity(frame({ kind: 'channel', detail: 'SR01:HCM1:SP' }));
    await flush();

    await operate(strip);

    expect(mount.getAttribute('tabindex')).toBe('0');
  });
});

describe('set_workspace rows', () => {
  /**
   * A set_workspace row as the panel proxy records it.
   * @param {object} workspace
   * @returns {AgentActivityFrame}
   */
  const batchFrame = (workspace) =>
    /** @type {AgentActivityFrame} */ (
      /** @type {unknown} */ ({
        type: 'agent_activity',
        tool: WORKSPACE_TOOL,
        target: { kind: 'panel', panel: 'canopy', workspace },
        ts: 1234,
      })
    );
  const commands = [
    { cmd: 'open', key: 'library/sr-orbit' },
    { cmd: 'close_others', key: 's:library/sr-orbit' },
    { cmd: 'close_all' },
  ];
  const labelCanopy = (/** @type {string} */ id) => (id === 'canopy' ? 'SCREENS' : id);

  test.each([
    ['done', undefined, 'done'],
    ['pending', undefined, 'pending'],
    ['refused', 'no_window', 'refused: no_window'],
  ])('a %s batch names its verbs, keys and returned status', (status, reason, shown) => {
    const workspace = reason ? { commands, status, reason } : { commands, status };
    expect(formatActivity(batchFrame(workspace), { labelOf: labelCanopy })).toEqual({
      verb: 'agent sent SCREENS',
      subject: `open library/sr-orbit, close others s:library/sr-orbit, close all (${shown})`,
    });
  });

  test('commands past the listed ones are counted, and an empty batch still reads', () => {
    expect(
      formatActivity(batchFrame({ commands: [{ cmd: 'reopen' }], more: 4, status: 'done' })).subject
    ).toBe('reopen, +4 more (done)');
    expect(formatActivity(batchFrame({ status: 'error' })).subject).toBe('a batch (error)');
    expect(formatActivity(batchFrame({})).subject).toBe('a batch (unanswered)');
  });

  test('without a catalog label the raw panel id is shown', () => {
    expect(formatActivity(batchFrame({ commands, status: 'done' })).verb).toBe('agent sent canopy');
  });

  test('agent-chosen keys land as text, never markup', () => {
    const strip = makeStrip();
    strip.handleActivity(
      batchFrame({
        commands: [{ cmd: 'focus', key: '<img src=x onerror=alert(1)>' }],
        status: 'done',
      })
    );

    expect(mount.querySelector('img')).toBeNull();
    expect(mount.textContent).toContain('focus <img src=x onerror=alert(1)> (done)');
  });
});
