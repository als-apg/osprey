/**
 * Unit tests for the BLUESKY panel: its queue logic, its Results view, and
 * the shell that holds Plans | Queue | Results together.
 *
 * happy-dom environment (configured globally in vitest.config.js):
 *   npx vitest run tests/interfaces/bluesky_web/panel.test.mjs
 *
 * Three layers are exercised:
 *  - The pure queue decisions (`reduceQueueFrame`, `queueControls`,
 *    `describeProgress`, `classifyQueueRefusal`, the move-body builders,
 *    `historyRecords`) against literal wire frames — no DOM, no network.
 *  - `createQueueStream` with a fake EventSource constructor, so reconnect
 *    and malformed-frame handling run without a real stream.
 *  - `createResultsView` against a real (happy-dom) element bag and a stubbed
 *    `fetch`, which is the only way to pin the record-404-but-data-present
 *    case the bridge documents.
 */

import { readFileSync } from 'node:fs';
import { cwd } from 'node:process';

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

import { FACILITY_ZONE, VIEWER_ZONE, stampFacilityZone } from '../_support/facility-zone.mjs';
import { fakeEventSourceClass } from '../_support/event-source.mjs';

import {
  ABORT_LABEL,
  CANCEL_CLEAR_LABEL,
  CONFIRM_ABORT_LABEL,
  CONFIRM_CLEAR_LABEL,
  CONTROL_HINTS,
  CONFIRM_WITHDRAW_STOP_LABEL,
  MENU_ENTRY,
  MENU_ID,
  QUEUE_ACTIVE_MANAGER_STATES,
  START_LABEL,
  STOP_LABEL,
  WITHDRAW_STOP_LABEL,
  abortButtonClass,
  abortButtonLabel,
  abortControl,
  abortOutcomeTone,
  abortRefusalTone,
  abortSuccessMessage,
  awaitingApproval,
  awaitingApprovalLine,
  classifyQueueRefusal,
  clearControl,
  clearMenuEntries,
  createInitialQueueState,
  createQueueStream,
  describeProgress,
  describeQueueStatus,
  enqueuePresentation,
  haltsPinned,
  finishedRunId,
  historyChanged,
  historyClearConfirmNote,
  historyClearControl,
  historyEmptyState,
  historyRecords,
  removalRecords,
  itemParamSummary,
  itemRunId,
  moveDownBody,
  moveUpBody,
  queueArmed,
  queueChip,
  queueChipDetail,
  queueClearConfirmNote,
  queueControls,
  queueEmptyState,
  reduceQueueFrame,
  refusalTone,
  stopButtonClass,
  stopButtonLabel,
  stripControls,
  writeOutcomeTone,
} from '../../../src/osprey/interfaces/bluesky_web/panels/bluesky/queue-client.js';
import {
  badgeToneForStatus,
  createResultsView,
  formatCell,
  runMetaParts,
  shouldKeepPolling,
} from '../../../src/osprey/interfaces/bluesky_web/panels/bluesky/results-view.js';
// The absolute specifier the panel itself imports, so the `setTheme()` this
// file calls drives the very same subscriber set `createResultsView` joins.
import { setTheme } from '/design-system/js/theme-manager.js';

/** A manager summary in the shape `_status_summary` publishes. */
function summary(overrides = {}) {
  return {
    available: true,
    manager_state: 'idle',
    worker_environment_exists: true,
    items_in_queue: 0,
    items_in_history: 0,
    running_item_uid: null,
    plan_queue_uid: 'q1',
    plan_history_uid: 'h1',
    queue_stop_pending: false,
    queue_autostart_enabled: false,
    ...overrides,
  };
}

function item(overrides = {}) {
  return {
    item_uid: 'uid-1',
    name: 'grid_scan',
    item_type: 'plan',
    kwargs: {},
    meta: { osprey_run_id: 'run-1' },
    ...overrides,
  };
}

function frame(overrides = {}) {
  return { type: 'queue', status: summary(), items: [], running_item: null, ...overrides };
}

// ---------------------------------------------------------------------------
// Frame reduction
// ---------------------------------------------------------------------------

describe('reduceQueueFrame', () => {
  test('a hello frame seeds state and marks the stream connected', () => {
    const next = reduceQueueFrame(createInitialQueueState(), frame({ type: 'hello' }));
    expect(next.connected).toBe(true);
    expect(next.frames).toBe(1);
    expect(next.status?.manager_state).toBe('idle');
  });

  test('frames are full snapshots — a later frame replaces, never merges', () => {
    const first = reduceQueueFrame(
      createInitialQueueState(),
      frame({ items: [item(), item({ item_uid: 'uid-2' })] })
    );
    const second = reduceQueueFrame(first, frame({ items: [item({ item_uid: 'uid-9' })] }));
    expect(second.items.map((i) => i.item_uid)).toEqual(['uid-9']);
  });

  test('the running item is carried through with its progress record', () => {
    const running = item({ item_uid: 'uid-r', progress: { rows_seen: 4, fraction: 0.5 } });
    const next = reduceQueueFrame(createInitialQueueState(), frame({ running_item: running }));
    expect(next.runningItem?.progress.rows_seen).toBe(4);
  });

  test('an unrecognized or malformed frame leaves state untouched by identity', () => {
    const state = reduceQueueFrame(createInitialQueueState(), frame({ items: [item()] }));
    expect(reduceQueueFrame(state, { type: 'heartbeat' })).toBe(state);
    expect(reduceQueueFrame(state, null)).toBe(state);
    expect(reduceQueueFrame(state, 'nonsense')).toBe(state);
    // The point of the identity check: a bad frame must not blank a live queue.
    expect(state.items).toHaveLength(1);
  });

  test('a non-array items field degrades to an empty list rather than throwing', () => {
    const next = reduceQueueFrame(createInitialQueueState(), frame({ items: null }));
    expect(next.items).toEqual([]);
  });

  test('non-object entries in items are dropped', () => {
    const next = reduceQueueFrame(createInitialQueueState(), frame({ items: [item(), null, 7] }));
    expect(next.items).toHaveLength(1);
  });

  test('an empty running_item object reads as no running item', () => {
    const next = reduceQueueFrame(createInitialQueueState(), frame({ running_item: null }));
    expect(next.runningItem).toBeNull();
  });
});

describe('finishedRunId', () => {
  test('a run leaving the running slot is reported by its OSPREY run id', () => {
    expect(finishedRunId(item(), null)).toBe('run-1');
  });

  test('a handover to the next run reports the one that finished', () => {
    const next = item({ item_uid: 'uid-2', meta: { osprey_run_id: 'run-2' } });
    expect(finishedRunId(item(), next)).toBe('run-1');
  });

  test('the same run still running has not finished', () => {
    expect(finishedRunId(item(), item())).toBe(null);
  });

  test('nothing was running, so nothing finished', () => {
    expect(finishedRunId(null, item())).toBe(null);
    expect(finishedRunId(null, null)).toBe(null);
  });

  test('an out-of-band item without an OSPREY run id has no run to follow', () => {
    expect(finishedRunId(item({ meta: {} }), null)).toBe(null);
  });
});

describe('historyChanged', () => {
  test('a moved history uid asks for a re-fetch', () => {
    expect(historyChanged(summary(), summary({ plan_history_uid: 'h2' }))).toBe(true);
  });

  test('a moved item count asks for a re-fetch', () => {
    expect(historyChanged(summary(), summary({ items_in_history: 3 }))).toBe(true);
  });

  test('a run leaving the running slot asks for a re-fetch', () => {
    expect(historyChanged(summary({ running_item_uid: 'uid-1' }), summary())).toBe(true);
  });

  test('an unchanged summary does not', () => {
    expect(historyChanged(summary(), summary())).toBe(false);
  });

  test('the first summary always does, and an unavailable one never does', () => {
    expect(historyChanged(null, summary())).toBe(true);
    expect(historyChanged(summary(), null)).toBe(false);
  });
});

// ---------------------------------------------------------------------------
// Status + controls
// ---------------------------------------------------------------------------

describe('describeQueueStatus', () => {
  const AWAITING = {
    id: '8ea3ac4bc0ba4583a1aaf0f08c50df77',
    owner: 'alice',
    target: 'va',
    steps: 13,
    channels: ['SR:MAG:HCM:01:CURRENT:SP'],
    label: 'bluesky grid_scan: 3 write(s) seen + 10 headroom',
  };

  test('a running plan waiting on a write request reads as awaiting approval, not running', () => {
    // The manager calls it executing; the plan has moved nothing and waits for
    // a person, and the chip and note say who and where.
    const described = describeQueueStatus(
      summary({ manager_state: 'executing_queue', awaiting_approval: AWAITING })
    );
    expect(described).toMatchObject({ label: 'awaiting approval', tone: 'warn' });
    expect(described.note).toContain('alice to approve 13 writes on va');
    expect(described.note).toContain('Nothing has moved yet');
    expect(described.hint).toContain('Programs → Review');
  });

  test('a request beside an idle manager is not a waiting plan', () => {
    const described = describeQueueStatus(
      summary({ queue_autostart_enabled: true, awaiting_approval: AWAITING })
    );
    expect(described.label).toBe('ready');
  });

  test('a malformed awaiting_approval is ignored, never shown half-read', () => {
    for (const awaiting of [null, 'yes', { owner: 'alice' }, { ...AWAITING, steps: '13' }]) {
      expect(awaitingApproval(summary({ awaiting_approval: awaiting }))).toBeNull();
      expect(
        describeQueueStatus(
          summary({ manager_state: 'executing_queue', awaiting_approval: awaiting })
        ).label
      ).toBe('running');
    }
  });

  test("the running card's line names the approver, the count and where to answer", () => {
    expect(awaitingApprovalLine({ owner: 'alice', target: 'va', steps: 1 })).toBe(
      'Waiting for alice to approve 1 write on va — web terminal: write switch → Programs → Review'
    );
  });

  test('an unreadable manager reads as an error with its reason', () => {
    const described = describeQueueStatus({ available: false, reason: 'manager_unreachable' });
    expect(described.tone).toBe('err');
    expect(described.label).toBe('unavailable');
    expect(described.note).toContain('manager_unreachable');
  });

  test("an unavailable summary's hint is the bridge's own sentence", () => {
    const unavailable = {
      available: false,
      reason: 'manager_not_configured',
      retryable: false,
      detail: 'No queue server is configured for this deployment.',
    };
    expect(describeQueueStatus(unavailable).hint).toBe(unavailable.detail);
  });

  test('an unavailable summary with no sentence falls back to the generic hint', () => {
    for (const detail of [undefined, '', 42]) {
      expect(
        describeQueueStatus({ available: false, reason: 'manager_unreachable', detail }).hint
      ).toBe('The queue server cannot be reached.');
    }
  });

  test('the badge speaks the operator vocabulary, never the raw manager word', () => {
    // "idle" is the queue server's word for "nothing to do"; to an operator it
    // reads as "waiting for input", which is exactly wrong for a queue that
    // was never started. The badge says which of the two it is.
    expect(describeQueueStatus(summary())).toMatchObject({ label: 'stopped', tone: 'neutral' });
    expect(describeQueueStatus(summary({ queue_autostart_enabled: true }))).toMatchObject({
      label: 'ready',
      tone: 'ok',
    });
    expect(describeQueueStatus(summary({ manager_state: 'starting_queue' }))).toMatchObject({
      label: 'starting',
      tone: 'info',
    });
    for (const managerState of ['executing_queue', 'executing_task']) {
      expect(describeQueueStatus(summary({ manager_state: managerState }))).toMatchObject({
        label: 'running',
        tone: 'info',
      });
    }
    expect(describeQueueStatus(summary({ manager_state: 'paused' }))).toMatchObject({
      label: 'paused',
      tone: 'warn',
    });
  });

  test('a pending stop outranks running — the operator asked for it', () => {
    const described = describeQueueStatus(
      summary({ manager_state: 'executing_queue', queue_stop_pending: true })
    );
    expect(described.label).toBe('stopping after current');
    expect(described.tone).toBe('warn');
  });

  test('an armed queue with no worker environment is not "ready"', () => {
    // Autostart drains only once the environment is open; saying "ready"
    // while it is closed promises a run that will not happen.
    const described = describeQueueStatus(
      summary({ queue_autostart_enabled: true, worker_environment_exists: false })
    );
    expect(described.label).toBe('environment closed');
    expect(described.tone).toBe('warn');
  });

  test('the raw manager word is kept for the tooltip', () => {
    expect(describeQueueStatus(summary()).raw).toBe('idle');
    expect(describeQueueStatus(summary({ manager_state: 'executing_task' })).raw).toBe(
      'executing_task'
    );
  });

  test('an unrecognized manager state is shown raw, as doubt', () => {
    const described = describeQueueStatus(summary({ manager_state: 'closing_environment' }));
    expect(described.label).toBe('closing_environment');
    expect(described.tone).toBe('warn');
  });

  test('a null status reads as unavailable rather than throwing', () => {
    expect(describeQueueStatus(null).label).toBe('unavailable');
  });
});

describe('queueChip', () => {
  /** @param {Record<string, unknown>} overrides */
  const connected = (overrides = {}) => ({
    ...createInitialQueueState(),
    connected: true,
    status: summary(overrides),
  });

  test('no frame yet is the pulsing connecting chip, whatever the stale summary says', () => {
    const chip = queueChip(createInitialQueueState());
    expect(chip).toMatchObject({ label: 'connecting…', tone: 'connecting' });
    expect(chip.hint).toBe('Waiting for the queue stream.');
    // A dropped stream reads the same, even over a summary that was ready.
    const dropped = { ...connected({ queue_autostart_enabled: true }), connected: false };
    expect(queueChip(dropped).tone).toBe('connecting');
  });

  test('every badge state maps onto a chip state; the stopped queue is the plain chip', () => {
    expect(queueChip(connected()).tone).toBeNull();
    expect(queueChip(connected({ queue_autostart_enabled: true })).tone).toBe('ok');
    expect(queueChip(connected({ manager_state: 'executing_queue' })).tone).toBe('info');
    expect(queueChip(connected({ manager_state: 'paused' })).tone).toBe('warn');
    const unreadable = { ...createInitialQueueState(), connected: true, status: null };
    expect(queueChip(unreadable)).toMatchObject({ label: 'unavailable', tone: 'err' });
    // The label is the badge's own word, so the two can never disagree.
    expect(queueChip(connected({ manager_state: 'executing_task' })).label).toBe(
      describeQueueStatus(summary({ manager_state: 'executing_task' })).label
    );
  });

  test('the popover carries the technical detail and one sentence per control', () => {
    const unreadable = {
      ...createInitialQueueState(),
      connected: true,
      status: { available: false, reason: 'manager_unreachable' },
    };
    const detail = queueChipDetail(unreadable);
    expect(detail.title).toBe('Queue: unavailable');
    // The bridge's reason lives here, off the page.
    expect(detail.text).toContain('manager_unreachable');
    expect(detail.rows.map((row) => row.label)).toEqual([
      START_LABEL,
      STOP_LABEL,
      ABORT_LABEL,
      'Clear waiting plans',
    ]);
    expect(detail.rows.map((row) => row.value)).toEqual([
      CONTROL_HINTS.start,
      CONTROL_HINTS.stop,
      CONTROL_HINTS.abort,
      CONTROL_HINTS.clear,
    ]);
    // The manager's own word rides in the state sentence.
    expect(queueChipDetail(connected({ manager_state: 'executing_queue' })).text).toContain(
      'manager: executing_queue'
    );
  });
});

describe('queueArmed', () => {
  test('armed means the manager will drain what it is given', () => {
    expect(queueArmed(summary({ queue_autostart_enabled: true }))).toBe(true);
    expect(queueArmed(summary())).toBe(false);
    expect(queueArmed(null)).toBe(false);
    expect(queueArmed({ available: false, queue_autostart_enabled: true })).toBe(false);
  });
});

describe('queueControls', () => {
  /**
   * @param {any} status
   * @param {any[]} [items]
   * @param {any} [runningItem]
   */
  function stateWith(status, items = [], runningItem = null) {
    return { status, items, runningItem, connected: true, frames: 1 };
  }

  test('an unreadable manager disables start but never the halt', () => {
    const controls = queueControls(stateWith({ available: false, reason: 'x' }));
    expect(controls.start.disabled).toBe(true);
    expect(controls.start.reason).toBeTruthy();
    // An unreadable manager summary is exactly when an operator most needs to
    // send a halt; what this panel knows becomes advisory text, not a gate.
    expect(controls.stop).not.toHaveProperty('disabled');
    expect(controls.stop.note).toContain('still sent');
  });

  test('start is live on a stopped queue, with or without items', () => {
    // Start arms the queue: it drains what is there AND what arrives later,
    // so an empty stopped queue is a legitimate thing to start.
    expect(queueControls(stateWith(summary(), [item()])).start).toEqual({
      disabled: false,
      reason: null,
    });
    expect(queueControls(stateWith(summary())).start).toEqual({ disabled: false, reason: null });
  });

  test('start is off once the queue is armed — there is nothing left to start', () => {
    const armed = queueControls(stateWith(summary({ queue_autostart_enabled: true })));
    expect(armed.start).toEqual({ disabled: true, reason: 'The queue is already started.' });
  });

  test('every active manager state closes start with the running wording', () => {
    for (const managerState of QUEUE_ACTIVE_MANAGER_STATES) {
      const controls = queueControls(stateWith(summary({ manager_state: managerState }), [item()]));
      expect(controls.start).toEqual({ disabled: true, reason: 'The queue is already running.' });
    }
  });

  // The queue server owns the manager-state vocabulary and it grows. A state
  // this bundle cannot name is a state whose meaning the browser does not
  // know, so the only safe reading is that the queue may be busy — Start is
  // dead, and the halt is untouched.
  test('a manager state this panel cannot name closes start and is named in the reason', () => {
    const controls = queueControls(stateWith(summary({ manager_state: 'closing_environment' })));
    expect(controls.start.disabled).toBe(true);
    expect(controls.start.reason).toContain('closing_environment');
    expect(controls.stop).not.toHaveProperty('disabled');
    expect(controls.stop.note).toContain('closing_environment');
    expect(controls.stop.note).toContain('still sent');
  });

  test('a readable summary reporting no state at all closes start too', () => {
    const controls = queueControls(stateWith(summary({ manager_state: null })));
    expect(controls.start).toEqual({
      disabled: true,
      reason: 'The queue manager reported no state.',
    });
    expect(controls.stop).not.toHaveProperty('disabled');
    expect(controls.stop.note).toContain('reported no state');
    expect(controls.stop.note).toContain('still sent');
  });

  test('an unreadable manager outranks whatever else the summary claims', () => {
    // A summary that could not be read is not evidence the queue is idle, so
    // that reason is the one shown even when a populated queue and a state
    // this panel can still see would otherwise light the button up.
    expect(queueControls(stateWith(null, [item()])).start).toEqual({
      disabled: true,
      reason: 'The queue manager could not be read.',
    });
    const stale = queueControls(stateWith({ available: false, manager_state: 'idle' }, [item()]));
    expect(stale.start).toEqual({
      disabled: true,
      reason: 'The queue manager could not be read.',
    });
  });

  test('a queue with no uid closes start: there is no list to name', () => {
    // A start names the list on screen. One that names none is "start whatever
    // is queued", which nobody looking at this panel has approved.
    for (const uid of [null, undefined, '']) {
      const { start } = queueControls(stateWith(summary({ plan_queue_uid: uid }), [item()]));
      expect(start.disabled).toBe(true);
      expect(start.reason).toContain('no id for this list');
    }
  });

  test('the halt has NO disabled state in any queue condition', () => {
    // The bridge leaves a plain stop completely ungated by design, so there is
    // no state in which this panel may refuse to send one. The shape carries
    // no `disabled` key at all — a key that is always false is an invitation
    // to start setting it.
    const conditions = [
      summary(),
      summary({ manager_state: 'executing_queue' }),
      summary({ manager_state: 'paused' }),
      summary({ queue_stop_pending: true }),
      summary({ manager_state: 'closing_environment' }),
      summary({ manager_state: null }),
      { available: false, reason: 'manager_unreachable' },
      null,
    ];
    for (const status of conditions) {
      expect(queueControls(stateWith(status)).stop).not.toHaveProperty('disabled');
    }
  });

  test('a plain stop is never marked as arming, whatever the queue is doing', () => {
    const idle = queueControls(stateWith(summary())).stop;
    const active = queueControls(stateWith(summary({ manager_state: 'executing_queue' }))).stop;
    expect(idle.body).toEqual({ cancel: false });
    expect(active.body).toEqual({ cancel: false });
    expect(idle.arming).toBe(false);
    expect(active.arming).toBe(false);
    // An idle queue is advisory context, not a refusal.
    expect(idle.note).toContain('still accepted');
    expect(active.note).toBeNull();
  });

  test('a pending stop flips the control to a withdrawal, marked as arming', () => {
    const controls = queueControls(
      stateWith(summary({ manager_state: 'executing_queue', queue_stop_pending: true }))
    );
    expect(controls.stop.body).toEqual({ cancel: true });
    expect(controls.stop.arming).toBe(true);
    // The consequence, spelled out: this un-halts a queue a human halted.
    expect(controls.stop.note).toContain('keep draining');
  });
});

describe('haltsPinned', () => {
  /**
   * @param {any} status
   * @param {any} [runningItem]
   * @param {boolean} [connected]
   */
  function stateWith(status, runningItem = null, connected = true) {
    return { status, items: [], runningItem, connected, frames: connected ? 1 : 0 };
  }

  test('a provably dormant queue does not pin the halts onto every tab', () => {
    expect(haltsPinned(stateWith(summary()))).toBe(false);
    // Armed but idle is dormant too: nothing is moving. The moment an item
    // lands the manager leaves idle, and the next frame pins them.
    expect(haltsPinned(stateWith(summary({ queue_autostart_enabled: true })))).toBe(false);
  });

  test('no frame yet pins the halts', () => {
    // First paint is exactly when a queue may already be executing; hiding is
    // earned by knowledge, and before the first frame there is none.
    expect(haltsPinned(createInitialQueueState())).toBe(true);
  });

  test('a dropped stream pins them even with a stale idle summary', () => {
    expect(haltsPinned(stateWith(summary(), null, false))).toBe(true);
  });

  test('an unreadable manager pins them', () => {
    expect(haltsPinned(stateWith({ available: false, reason: 'x' }))).toBe(true);
    expect(haltsPinned(stateWith(null))).toBe(true);
  });

  test('a missing or unrecognized manager state pins them', () => {
    // An unknown state string is doubt, and doubt shows the halts — the
    // default direction is VISIBLE, so only states this predicate can
    // positively call dormant may hide.
    expect(haltsPinned(stateWith(summary({ manager_state: null })))).toBe(true);
    expect(haltsPinned(stateWith(summary({ manager_state: 'closing_environment' })))).toBe(true);
  });

  test('every active manager state pins them', () => {
    for (const managerState of QUEUE_ACTIVE_MANAGER_STATES) {
      expect(haltsPinned(stateWith(summary({ manager_state: managerState })))).toBe(true);
    }
  });

  test('a pending stop pins them — the withdrawal must stay visible', () => {
    expect(haltsPinned(stateWith(summary({ queue_stop_pending: true })))).toBe(true);
  });

  test('a running item pins them regardless of the summary', () => {
    expect(haltsPinned(stateWith(summary(), item()))).toBe(true);
  });
});

describe('stripControls', () => {
  /**
   * @param {any} status
   * @param {any} [runningItem]
   */
  function stateWith(status, runningItem = null) {
    return { status, items: [], runningItem, connected: true, frames: 1 };
  }

  test('the Queue view is the control panel: every control, every state', () => {
    expect(stripControls(stateWith(summary()), 'queue')).toEqual({
      start: true,
      halts: true,
      dormant: true,
    });
    expect(
      stripControls(stateWith(summary({ manager_state: 'executing_queue' })), 'queue')
    ).toEqual({ start: true, halts: true, dormant: false });
    expect(stripControls(createInitialQueueState(), 'queue')).toEqual({
      start: true,
      halts: true,
      dormant: false,
    });
  });

  test('on the other views a dormant queue is its chip, nothing more', () => {
    for (const view of ['plans', 'results']) {
      expect(stripControls(stateWith(summary()), view)).toMatchObject({
        start: false,
        halts: false,
      });
      expect(
        stripControls(stateWith(summary({ queue_autostart_enabled: true })), view)
      ).toMatchObject({ start: false, halts: false });
    }
  });

  test('on the other views the halts appear the moment anything is moving or in doubt', () => {
    for (const view of ['plans', 'results']) {
      expect(stripControls(stateWith(summary(), item()), view)).toMatchObject({
        start: false,
        halts: true,
        dormant: false,
      });
      expect(stripControls(stateWith(summary({ manager_state: 'paused' })), view)).toMatchObject({
        start: false,
        halts: true,
        dormant: false,
      });
      expect(stripControls(createInitialQueueState(), view)).toMatchObject({
        start: false,
        halts: true,
        dormant: false,
      });
    }
  });

  test('start never leaves the Queue view', () => {
    for (const view of ['plans', 'results']) {
      expect(stripControls(stateWith(summary(), item()), view).start).toBe(false);
      expect(stripControls(createInitialQueueState(), view).start).toBe(false);
    }
  });

  test('dormant is a visual weight, decided by the same rule that pins the halts', () => {
    // A quiet halt is still a halt: `dormant` never hides or disables — it
    // only says whether the panel positively knows nothing is moving.
    expect(stripControls(stateWith(summary()), 'queue').dormant).toBe(true);
    expect(stripControls(stateWith(summary({ queue_stop_pending: true })), 'queue').dormant).toBe(
      false
    );
    expect(stripControls(stateWith(null), 'queue').dormant).toBe(false);
  });
});

describe('historyClearControl', () => {
  const RUN = { id: 'r1', status: 'completed', planName: null, error: null };
  const WITHDRAWAL = { at: '2026-09-19T21:05:00+00:00', time: '21:05', text: 'anna removed orm' };

  test('dead until history has been read, and with nothing listed', () => {
    expect(historyClearControl([], [], false)).toEqual({
      disabled: true,
      reason: 'Completed runs could not be loaded.',
    });
    expect(historyClearControl([], [], true)).toEqual({
      disabled: true,
      reason: 'Nothing listed.',
    });
  });

  test('live once a completed run is listed', () => {
    expect(historyClearControl([RUN], [], true)).toEqual({ disabled: false, reason: null });
  });

  test('live on withdrawals alone — the one write behind it clears those too', () => {
    expect(historyClearControl([], [WITHDRAWAL], true)).toEqual({ disabled: false, reason: null });
  });

  test('rows on screen beat an unread runs half: they are still removable', () => {
    expect(historyClearControl([], [WITHDRAWAL], false)).toEqual({
      disabled: false,
      reason: null,
    });
  });
});

describe('historyClearConfirmNote', () => {
  test('names the half that is there, singular and plural', () => {
    expect(historyClearConfirmNote(1, 0)).toBe('Remove the completed run from the list?');
    expect(historyClearConfirmNote(3, 0)).toBe('Remove all 3 completed runs from the list?');
    expect(historyClearConfirmNote(0, 1)).toBe('Remove the removed-plan row from the list?');
    expect(historyClearConfirmNote(0, 2)).toBe('Remove the 2 removed-plan rows from the list?');
  });

  test('names both halves when the card holds both', () => {
    expect(historyClearConfirmNote(3, 2)).toBe(
      'Remove all 3 completed runs and the 2 removed-plan rows from the list?'
    );
  });

  test('nothing listed has nothing to say', () => {
    expect(historyClearConfirmNote(0, 0)).toBeNull();
  });
});

describe('queueClearConfirmNote', () => {
  test('says what the confirm removes, and that the running plan stays', () => {
    expect(queueClearConfirmNote(1)).toBe(
      'Remove the waiting plan? The running plan is not touched.'
    );
    expect(queueClearConfirmNote(3)).toBe(
      'Remove all 3 waiting plans? The running plan is not touched.'
    );
    expect(queueClearConfirmNote(0)).toBeNull();
  });
});

describe('clearMenuEntries', () => {
  const LIVE = { disabled: false, reason: null };
  const DEAD = { disabled: true, reason: 'Nothing is waiting.' };

  test('the two Clears, destructive, each naming how many rows it removes', () => {
    expect(clearMenuEntries({ queue: LIVE, waiting: 3, history: LIVE, listed: 2 })).toEqual([
      {
        id: MENU_ENTRY.clearQueue,
        label: 'Clear waiting plans (3)…',
        disabled: false,
        danger: true,
      },
      { id: MENU_ENTRY.clearHistory, label: 'Clear history (2)…', disabled: false, danger: true },
    ]);
  });

  test('a dead Clear is disabled and claims no count it has not read', () => {
    const entries = clearMenuEntries({ queue: DEAD, waiting: 2, history: DEAD, listed: 0 });
    expect(entries.map((entry) => entry.label)).toEqual(['Clear waiting plans…', 'Clear history…']);
    expect(entries.every((entry) => entry.disabled)).toBe(true);
  });
});

describe('historyChanged: the bridge-owned key', () => {
  test('a withdrawal moves queue_removals and no history key — still a re-fetch', () => {
    expect(historyChanged(summary({ queue_removals: 0 }), summary({ queue_removals: 1 }))).toBe(
      true
    );
  });

  test('a run removed elsewhere moves runs_removed and nothing else — still a re-fetch', () => {
    expect(historyChanged(summary({ runs_removed: 0 }), summary({ runs_removed: 1 }))).toBe(true);
  });
});

describe('clearControl', () => {
  /** @param {any} status @param {any[]} [items] */
  function stateWith(status, items = []) {
    return { status, items, runningItem: null, connected: true, frames: 1 };
  }

  test('live only when there is something waiting to remove', () => {
    expect(clearControl(stateWith(summary(), [item()]))).toEqual({ disabled: false, reason: null });
    expect(clearControl(stateWith(summary()))).toEqual({
      disabled: true,
      reason: 'Nothing is waiting.',
    });
    expect(clearControl(stateWith(null, [item()]))).toEqual({
      disabled: true,
      reason: 'The queue manager could not be read.',
    });
  });

  test('the running plan is not the clear control’s business', () => {
    // Items are the WAITING plans; a running item alone leaves nothing to clear.
    const running = {
      status: summary(),
      items: [],
      runningItem: item(),
      connected: true,
      frames: 1,
    };
    expect(clearControl(running).disabled).toBe(true);
  });

  test('both confirming controls arm to the same one-word label', () => {
    expect(CONFIRM_CLEAR_LABEL).toBe(CONFIRM_ABORT_LABEL);
    expect(CANCEL_CLEAR_LABEL).toBe('Cancel');
  });
});

describe('plain-language hints', () => {
  test('every control has one sentence, and the badge one per state', () => {
    for (const key of /** @type {const} */ (['start', 'stop', 'abort', 'clear'])) {
      expect(CONTROL_HINTS[key]).toMatch(/^[A-Z].*\.$/);
    }
    const states = [
      summary(),
      summary({ queue_autostart_enabled: true }),
      summary({ manager_state: 'executing_queue' }),
      summary({ manager_state: 'starting_queue' }),
      summary({ manager_state: 'paused' }),
      summary({ manager_state: 'executing_queue', queue_stop_pending: true }),
      summary({ queue_autostart_enabled: true, worker_environment_exists: false }),
      { available: false, reason: 'x' },
      null,
    ];
    for (const status of states) {
      expect(describeQueueStatus(status).hint).toMatch(/^[A-Z]/);
    }
    // The manager's own word rides in the hint, so it is never hidden.
    expect(describeQueueStatus(summary()).hint).toContain('manager: idle');
    expect(describeQueueStatus(summary()).hint).toContain('Start');
  });
});

describe('enqueuePresentation', () => {
  test('an armed idle queue runs the plan — and the button says so', () => {
    const shown = enqueuePresentation(summary({ queue_autostart_enabled: true }));
    expect(shown.label).toBe('Run');
    expect(shown.note).toBe('Runs now.');
  });

  test('an armed busy queue takes its turn', () => {
    const shown = enqueuePresentation(
      summary({ queue_autostart_enabled: true, manager_state: 'executing_queue' })
    );
    expect(shown.label).toBe('Add to queue');
    expect(shown.note).toBe('Runs after the current plan.');
  });

  test('a stopped queue says where the start is', () => {
    const shown = enqueuePresentation(summary());
    expect(shown.label).toBe('Add to queue');
    expect(shown.note).toBe('The queue is stopped. Start it from the Queue tab.');
  });

  test('an unreadable queue promises nothing', () => {
    for (const status of [null, { available: false, reason: 'x' }]) {
      const shown = enqueuePresentation(status);
      expect(shown.label).toBe('Add to queue');
      expect(shown.note).toBe('');
    }
  });

  // `Run` / `Runs now.` is a claim about when the item executes, and it cannot
  // be made on a state the panel cannot read — armed or not.
  test('an unfamiliar manager state promises nothing about when the item runs', () => {
    for (const armed of [true, false]) {
      const shown = enqueuePresentation(
        summary({ manager_state: 'closing_environment', queue_autostart_enabled: armed })
      );
      expect(shown.label).toBe('Add to queue');
      expect(shown.note).toBe('The queue state is unfamiliar; the item waits its turn.');
      expect(shown.note).not.toContain('Runs');
    }
  });

  test('a busy queue that is not armed still queues behind the running plan', () => {
    // Autostart off, a start already in progress: the item sits behind the
    // running plan and drains with it — nothing here needs the Queue tab.
    const shown = enqueuePresentation(summary({ manager_state: 'executing_queue' }));
    expect(shown.label).toBe('Add to queue');
    expect(shown.note).toBe('Runs after the current plan.');
  });
});

describe('stop button presentation', () => {
  const plain = { body: { cancel: false }, arming: false, note: null };
  const withdrawal = { body: { cancel: true }, arming: true, note: 'consequence' };

  test('a plain stop is one click and never wears the caution class', () => {
    expect(stopButtonLabel(plain, false)).toBe(STOP_LABEL);
    expect(stopButtonClass(plain, false)).toBe('osprey-btn');
    // Even if a stale armed flag survives, a plain stop must not be painted as
    // the consequential action.
    expect(stopButtonClass(plain, true)).toBe('osprey-btn');
  });

  test('the withdrawal is two-step, and only the armed step is caution-styled', () => {
    expect(stopButtonLabel(withdrawal, false)).toBe(WITHDRAW_STOP_LABEL);
    expect(stopButtonClass(withdrawal, false)).toBe('osprey-btn');
    expect(stopButtonLabel(withdrawal, true)).toBe(CONFIRM_WITHDRAW_STOP_LABEL);
    expect(stopButtonClass(withdrawal, true)).toBe('osprey-btn confirm');
  });

  test('the caution class means armed-and-consequential, not merely "stop"', () => {
    // This is the regression that made the review: `.confirm` on the safe halt
    // and no `.confirm` on the hardware-arming withdrawal is exactly inverted
    // from the PLAN panel's meaning of the class.
    expect(stopButtonClass(plain, false)).not.toContain('confirm');
    expect(stopButtonClass(withdrawal, true)).toContain('confirm');
  });

  test('success is only green when nothing was armed', () => {
    expect(writeOutcomeTone(false)).toBe('ok');
    // Green is unreachable for any outcome that can move hardware.
    expect(writeOutcomeTone(true)).toBe('warn');
    expect(writeOutcomeTone(true)).not.toBe('ok');
  });

  test('the resting withdrawal label points the same way as its effect', () => {
    // "Cancel pending stop" scanned as MORE halting — opposite to what the
    // button does. At rest, before any confirm, the label must already say the
    // queue keeps going.
    expect(WITHDRAW_STOP_LABEL).not.toMatch(/cancel/i);
    expect(WITHDRAW_STOP_LABEL.toLowerCase()).toContain('keeps draining');
    expect(STOP_LABEL.toLowerCase()).toContain('stop');
  });
});

describe('empty states assert knowledge, not counts', () => {
  /**
   * @param {any} status
   * @param {any[]} [items]
   */
  function stateWith(status, items = []) {
    return { status, items, runningItem: null, connected: true, frames: 1 };
  }

  test('an unreadable manager never reads as an empty queue', () => {
    // The bridge sends `items: []` alongside an unavailable summary, so a
    // count-based empty state renders an outage as "nothing queued" — and an
    // operator who believes it enqueues a duplicate of pending work.
    const outage = queueEmptyState(stateWith({ available: false, reason: 'manager_unreachable' }));
    expect(outage).toMatchObject({
      hidden: false,
      icon: 'triangle-alert',
      message: 'Queue contents unknown',
    });
    // The halts are the part an operator must not doubt here.
    expect(outage.detail).toContain('Stop and Abort are still sent');
  });

  test('a genuinely empty queue says so, once it has actually been read', () => {
    const known = queueEmptyState(stateWith(summary()));
    expect(known).toEqual({ hidden: false, message: 'Nothing queued.' });
  });

  test('before the first frame the panel claims nothing', () => {
    const fresh = queueEmptyState(createInitialQueueState());
    expect(fresh.message).toContain('unknown');
  });

  test('a populated queue hides the empty state whatever the status says', () => {
    expect(queueEmptyState(stateWith(summary(), [item()])).hidden).toBe(true);
    expect(queueEmptyState(stateWith({ available: false }, [item()])).hidden).toBe(true);
  });

  test('history claims nothing until a fetch has actually landed', () => {
    const never = historyEmptyState([], [], false);
    expect(never.hidden).toBe(false);
    expect(never.message).toBe('Completed runs could not be loaded.');

    const loaded = historyEmptyState([], [], true);
    expect(loaded.message).toBe('No completed runs yet.');

    expect(historyEmptyState([{ id: 'r1' }], [], true).hidden).toBe(true);
  });

  test('withdrawal rows alone hide the history empty line, whatever the runs fetch did', () => {
    const WITHDRAWAL = { at: '2026-09-19T21:05:00+00:00', time: '21:05', text: 'anna removed orm' };
    expect(historyEmptyState([], [WITHDRAWAL], true)).toEqual({ hidden: true, message: '' });
    expect(historyEmptyState([], [WITHDRAWAL], false)).toEqual({ hidden: true, message: '' });
  });
});

// ---------------------------------------------------------------------------
// Reordering
// ---------------------------------------------------------------------------

describe('move bodies', () => {
  const items = [item({ item_uid: 'a' }), item({ item_uid: 'b' }), item({ item_uid: 'c' })];

  test('placement is relative to the neighbour uid, not an index', () => {
    expect(moveUpBody(items, 2)).toEqual({ before_uid: 'b' });
    expect(moveDownBody(items, 0)).toEqual({ after_uid: 'b' });
  });

  test('the ends have nowhere to go', () => {
    expect(moveUpBody(items, 0)).toBeNull();
    expect(moveDownBody(items, 2)).toBeNull();
  });

  test('an out-of-range index (a click racing a re-render) yields no request', () => {
    expect(moveUpBody(items, 99)).toBeNull();
    expect(moveDownBody(items, 99)).toBeNull();
    expect(moveDownBody([], 0)).toBeNull();
  });

  test('a neighbour with no uid yields no request rather than a broken body', () => {
    expect(moveUpBody([item({ item_uid: undefined }), item()], 1)).toBeNull();
  });
});

// ---------------------------------------------------------------------------
// Item identity and summaries
// ---------------------------------------------------------------------------

describe('itemRunId', () => {
  test('reads the OSPREY run id out of item metadata', () => {
    expect(itemRunId(item())).toBe('run-1');
  });

  test('an item enqueued out of band has none', () => {
    expect(itemRunId(item({ meta: {} }))).toBeNull();
    expect(itemRunId(item({ meta: undefined }))).toBeNull();
    expect(itemRunId(null)).toBeNull();
  });

  test('the bridge strips the plan stamp, and the run id still resolves', () => {
    // What the bridge actually puts on the wire: the enqueue path stamps both
    // `osprey_run_id` and `osprey_plan` into the item's metadata, and the
    // queue relays drop the latter. The join key survives that strip.
    expect(itemRunId(item({ meta: { osprey_run_id: 'run-1' } }))).toBe('run-1');
  });
});

describe('itemParamSummary', () => {
  test('kwargs ARE the plan params — no params envelope is opened', () => {
    expect(itemParamSummary(item({ kwargs: { readbacks: ['a', 'b'], num: 5 } }))).toBe(
      'readbacks=[2], num=5'
    );
    expect(itemParamSummary(item({ kwargs: { params: { num: 5 } } }))).toBe('params={…}');
  });

  test('long values are truncated and extra keys are counted, not dropped silently', () => {
    const summaryText = itemParamSummary(item({ kwargs: { a: 1, b: 2, c: 3, d: 4 } }));
    expect(summaryText).toContain('+1 more');
  });

  test('an item with no kwargs summarizes to nothing', () => {
    expect(itemParamSummary(item({ kwargs: {} }))).toBe('');
    expect(itemParamSummary(null)).toBe('');
  });
});

// ---------------------------------------------------------------------------
// Progress — the indeterminate rules
// ---------------------------------------------------------------------------

describe('describeProgress', () => {
  test('no progress record at all renders indeterminate, never 0%', () => {
    const view = describeProgress(null);
    expect(view.mode).toBe('indeterminate');
    expect(view.percent).toBeNull();
  });

  test('an unknown denominator renders indeterminate with the point count', () => {
    // The common case for an agent-authored session plan: the estimator only
    // recognizes the shipped plan shapes, so `fraction` is null while the plan
    // is running perfectly well.
    const view = describeProgress({
      rows_seen: 7,
      expected_points: null,
      fraction: null,
      complete: false,
    });
    expect(view.mode).toBe('indeterminate');
    expect(view.percent).toBeNull();
    expect(view.label).toBe('7 points so far');
  });

  test('a known denominator renders a percentage', () => {
    const view = describeProgress({
      rows_seen: 5,
      expected_points: 20,
      fraction: 0.25,
      complete: false,
    });
    expect(view.mode).toBe('determinate');
    expect(view.percent).toBe(25);
    expect(view.label).toBe('5 of 20 points');
  });

  test('a genuine zero is determinate 0%, distinct from unknown', () => {
    const view = describeProgress({
      rows_seen: 0,
      expected_points: 20,
      fraction: 0,
      complete: false,
    });
    expect(view.mode).toBe('determinate');
    expect(view.percent).toBe(0);
  });

  test('fraction 1.0 with complete false reads as finishing, not as stuck', () => {
    const view = describeProgress({
      rows_seen: 20,
      expected_points: 20,
      fraction: 1,
      complete: false,
    });
    expect(view.percent).toBe(100);
    expect(view.label).toContain('finishing');
    expect(view.complete).toBe(false);
  });

  test('rows_seen counts events and may exceed the stored rows', () => {
    const view = describeProgress({
      rows_seen: 12000,
      expected_points: 12000,
      fraction: 1,
      complete: true,
    });
    expect(view.label).toContain('12000 of 12000');
    expect(view.label).toContain('finished');
  });

  test('a completed run with an unknown denominator still reports honestly', () => {
    const view = describeProgress({
      rows_seen: 3,
      expected_points: null,
      fraction: null,
      complete: true,
    });
    expect(view.mode).toBe('indeterminate');
    expect(view.label).toBe('3 points — finished');
  });
});

// ---------------------------------------------------------------------------
// Refusals
// ---------------------------------------------------------------------------

describe('classifyQueueRefusal', () => {
  test('classifies on detail.code and surfaces detail.detail verbatim', () => {
    const sentence = 'Starting the queue requires an arming token; none is configured.';
    const refusal = classifyQueueRefusal(503, {
      detail: { code: 'launch_token_required', detail: sentence, manager_state: 'idle' },
    });
    expect(refusal.code).toBe('launch_token_required');
    expect(refusal.message).toBe(sentence);
    expect(refusal.managerState).toBe('idle');
  });

  test('a browse-only refusal keeps its capability record and its flip command', () => {
    const sentence =
      'This deployment serves the simulator in process, which speaks no Channel Access, ' +
      'so plans can be composed and validated but not executed. To execute plans, ' +
      'serve it from its container ' +
      '(`osprey set config.control_system.connector.virtual_accelerator.serving=container`) ' +
      'and redeploy.';
    const refusal = classifyQueueRefusal(409, {
      detail: {
        code: 'browse_only_connector',
        detail: sentence,
        capability: { can_execute: false, reason: 'browse_only_connector', detail: sentence },
      },
    });
    expect(refusal.code).toBe('browse_only_connector');
    expect(refusal.message).toBe(sentence);
    expect(refusal.capability.can_execute).toBe(false);
  });

  test('a TOP-LEVEL code is ignored — the queue relay never unwraps the envelope', () => {
    // Negative control for the silent-failure mode: reading `body.code` on the
    // queue surface finds nothing, and a panel that did would mis-classify
    // every refusal without ever erroring.
    const refusal = classifyQueueRefusal(409, {
      code: 'stale_draft_revision',
      detail: { code: 'queue_request_rejected', detail: 'the manager rejected the request' },
    });
    expect(refusal.code).toBe('queue_request_rejected');
  });

  test('the sidecar 502 (a plain-string detail) still yields a shown sentence', () => {
    const refusal = classifyQueueRefusal(502, { detail: 'bluesky bridge unreachable' });
    expect(refusal.code).toBeNull();
    expect(refusal.message).toBe('bluesky bridge unreachable');
  });

  test('a body-less or unparsable refusal still names its status', () => {
    expect(classifyQueueRefusal(500, null).message).toContain('500');
    expect(classifyQueueRefusal(409, { detail: { code: 'x', detail: '  ' } }).message).toContain(
      '409'
    );
  });

  test('a coded refusal is a warning; an uncoded failure is an error', () => {
    expect(refusalTone('launch_token_required')).toBe('warn');
    expect(refusalTone('launch_token_invalid')).toBe('warn');
    expect(refusalTone(null)).toBe('err');
  });

  test('a FAILED HALT is an error everywhere, not routine amber', () => {
    // `abort_pause_timeout` means the Run Engine never paused, so nothing was
    // aborted and the plan may still be moving hardware. Paired with the
    // by-design refusal above so this cannot pass by making everything `err`.
    expect(refusalTone('abort_pause_timeout')).toBe('err');
    expect(refusalTone('launch_token_required')).toBe('warn');
  });

  test('on the abort path a refusal is an error — except nothing to stop', () => {
    // Every refusal of an abort means the machine was not stopped, including
    // the codes other routes mint as by-design degraded states.
    expect(abortRefusalTone('manager_unreachable')).toBe('err');
    expect(abortRefusalTone('queue_request_rejected')).toBe('err');
    expect(abortRefusalTone('abort_pause_timeout')).toBe('err');
    expect(abortRefusalTone(null)).toBe('err');
    // ...but nothing was running, so nothing is moving: that is reassurance.
    expect(abortRefusalTone('nothing_running')).toBe('warn');
    // The escalation is per-call, not a second copy of the code table: the same
    // codes stay amber on the routes where they genuinely are by design.
    expect(refusalTone('manager_unreachable')).toBe('warn');
    expect(refusalTone('queue_request_rejected')).toBe('warn');
  });
});

// ---------------------------------------------------------------------------
// History records
// ---------------------------------------------------------------------------

describe('historyRecords', () => {
  test('keeps terminal runs only — the queue half already shows the rest', () => {
    const records = historyRecords([
      { id: 'r1', status: 'running', plan_name: 'orm' },
      { id: 'r2', status: 'pending', plan_name: 'orm' },
      { id: 'r3', status: 'completed', plan_name: 'grid_scan' },
      { id: 'r4', status: 'stopped', plan_name: 'orm' },
      { id: 'r5', status: 'error', plan_name: 'orm', error: 'boom' },
    ]);
    expect(records.map((r) => r.id)).toEqual(['r3', 'r4', 'r5']);
    expect(records[2].error).toBe('boom');
  });

  test('reads defensively: only `id` is required, everything else may be absent', () => {
    const records = historyRecords([{ id: 'r1', status: 'completed' }]);
    expect(records[0].planName).toBeNull();
    expect(records[0].error).toBeNull();
  });

  test('records with no usable id are skipped, not rendered as blanks', () => {
    expect(
      historyRecords([{ status: 'completed' }, { id: '', status: 'completed' }, null])
    ).toEqual([]);
  });

  test('a non-list response yields an empty list rather than throwing', () => {
    expect(historyRecords(null)).toEqual([]);
    expect(historyRecords({ detail: 'bluesky bridge unreachable' })).toEqual([]);
  });
});

// ---------------------------------------------------------------------------
// Removal records — the withdrawn queue work listed under the completed runs
// ---------------------------------------------------------------------------

/** One record as `GET /queue/removals` serves it. */
function removal(overrides = {}) {
  return {
    at: '2026-09-19T21:05:00+00:00',
    action: 'remove',
    owner: 'anna',
    uid: 'item-a',
    name: 'count_scan',
    item_type: 'plan',
    item_owner: 'bob',
    run_id: 'run-1',
    ...overrides,
  };
}

/**
 * *iso* rendered in *zone* with *opts*, straight from Intl, so every
 * expectation is computed independently of the module under test.
 * @param {string} zone
 * @param {Intl.DateTimeFormatOptions} opts
 * @param {string} iso
 */
const at = (zone, opts, iso) =>
  new Intl.DateTimeFormat(undefined, { ...opts, timeZone: zone }).format(new Date(iso));

/** @type {Intl.DateTimeFormatOptions} */
const CLOCK = { hour: '2-digit', minute: '2-digit', hourCycle: 'h23' };
/** @type {Intl.DateTimeFormatOptions} */
const DATED = {
  month: '2-digit',
  day: '2-digit',
  hour: '2-digit',
  minute: '2-digit',
  hourCycle: 'h23',
};

describe('removalRecords', () => {
  beforeEach(() => stampFacilityZone(FACILITY_ZONE));
  afterEach(() => stampFacilityZone(null));

  test('a removal names who did it and what they took', () => {
    const [record] = removalRecords([removal()]);
    expect(record.text).toBe('anna removed count_scan');
  });

  test('an abort says what it stopped, not what it removed', () => {
    const [record] = removalRecords([removal({ action: 'abort' })]);
    expect(record.text).toBe('anna aborted count_scan');
  });

  test('an owner-less record reads as the bare sentence, never as "unknown"', () => {
    expect(removalRecords([removal({ owner: null })])[0].text).toBe('removed count_scan');
    expect(removalRecords([removal({ owner: '' })])[0].text).toBe('removed count_scan');
  });

  test('a record with no plan name falls back to what its action says', () => {
    const cleared = removalRecords([removal({ action: 'clear', name: null })])[0];
    const aborted = removalRecords([removal({ action: 'abort', name: null })])[0];
    const removed = removalRecords([removal({ name: null })])[0];
    expect(cleared.text).toBe('anna cleared the queue');
    expect(aborted.text).toBe('anna aborted the running plan');
    expect(removed.text).toBe('anna removed a queued plan');
  });

  test("today's record shows the facility clock alone", () => {
    // Both instants fall on one calendar day in every candidate facility zone.
    const now = new Date('2026-09-19T21:30:00Z');
    const [record] = removalRecords([removal({ at: '2026-09-19T21:05:00Z' })], now);
    expect(record.time).toBe(at(FACILITY_ZONE, CLOCK, '2026-09-19T21:05:00Z'));
  });

  test('an older record carries its facility date, so yesterday cannot read as today', () => {
    const now = new Date('2026-09-19T21:30:00Z');
    const [record] = removalRecords([removal({ at: '2026-09-18T21:05:00Z' })], now);
    expect(record.time).toBe(at(FACILITY_ZONE, DATED, '2026-09-18T21:05:00Z'));
  });

  test('the same clock time in another year is still dated', () => {
    const now = new Date('2026-09-19T21:30:00Z');
    const [record] = removalRecords([removal({ at: '2025-09-19T21:05:00Z' })], now);
    expect(record.time).toBe(at(FACILITY_ZONE, DATED, '2025-09-19T21:05:00Z'));
  });

  test('"today" is the facility calendar\'s day', () => {
    stampFacilityZone('Asia/Tokyo');
    // 00:30 on the 20th in Tokyo.
    const now = new Date('2026-09-19T15:30:00Z');
    // 00:10 on the 20th: today.
    const [today] = removalRecords([removal({ at: '2026-09-19T15:10:00Z' })], now);
    expect(today.time).toBe(at('Asia/Tokyo', CLOCK, '2026-09-19T15:10:00Z'));
    // 23:30 on the 19th, the same UTC day as now: dated.
    const [yesterday] = removalRecords([removal({ at: '2026-09-19T14:30:00Z' })], now);
    expect(yesterday.time).toBe(at('Asia/Tokyo', DATED, '2026-09-19T14:30:00Z'));
  });

  test('a viewer on the facility clock reads the same digits unlabelled', () => {
    stampFacilityZone(VIEWER_ZONE);
    const now = new Date('2026-09-19T21:30:00Z');
    const [record] = removalRecords([removal({ at: '2026-09-19T21:05:00Z' })], now);
    expect(record.time).toBe(at(VIEWER_ZONE, CLOCK, '2026-09-19T21:05:00Z'));
  });

  test('unparseable stays empty rather than Invalid Date', () => {
    expect(removalRecords([removal({ at: 'not a time' })])[0].time).toBe('');
    expect(removalRecords([removal({ at: null })])[0].time).toBe('');
  });

  test('an action this panel cannot describe is skipped, not guessed at', () => {
    expect(removalRecords([removal({ action: 'reordered' }), removal({ action: null })])).toEqual(
      []
    );
  });

  test('order is the bridge’s — newest first, untouched', () => {
    const records = removalRecords([removal({ name: 'newest' }), removal({ name: 'oldest' })]);
    expect(records.map((r) => r.text)).toEqual(['anna removed newest', 'anna removed oldest']);
  });

  test('a non-list response yields an empty list rather than throwing', () => {
    expect(removalRecords(null)).toEqual([]);
    expect(removalRecords({ detail: 'bluesky bridge unreachable' })).toEqual([]);
    expect(removalRecords([null, 'junk'])).toEqual([]);
  });
});

// ---------------------------------------------------------------------------
// SSE transport
// ---------------------------------------------------------------------------

describe('createQueueStream', () => {
  const FakeEventSource = fakeEventSourceClass();

  beforeEach(() => {
    FakeEventSource.opened = [];
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  test('parsed frames reach onFrame and mark the stream connected', () => {
    /** @type {any[]} */
    const frames = [];
    /** @type {boolean[]} */
    /** @type {boolean[]} */
    const connections = [];
    createQueueStream('/queue/events', {
      onFrame: (f) => frames.push(f),
      onConnectionChange: (c) => connections.push(c),
      EventSourceCtor: /** @type {any} */ (FakeEventSource),
    });
    FakeEventSource.opened[0].onmessage?.({ data: JSON.stringify(frame({ type: 'hello' })) });
    expect(frames[0].type).toBe('hello');
    expect(connections).toEqual([true]);
  });

  test('a malformed frame is ignored rather than killing the stream', () => {
    /** @type {any[]} */
    const frames = [];
    createQueueStream('/queue/events', {
      onFrame: (f) => frames.push(f),
      EventSourceCtor: /** @type {any} */ (FakeEventSource),
    });
    const source = FakeEventSource.opened[0];
    expect(() => source.onmessage?.({ data: 'not json' })).not.toThrow();
    source.onmessage?.({ data: JSON.stringify(frame()) });
    expect(frames).toHaveLength(1);
  });

  test('a dropped connection reports disconnected and reconnects with backoff', () => {
    /** @type {boolean[]} */
    const connections = [];
    createQueueStream('/queue/events', {
      onFrame: () => {},
      onConnectionChange: (c) => connections.push(c),
      EventSourceCtor: /** @type {any} */ (FakeEventSource),
    });
    FakeEventSource.opened[0].onerror?.();
    expect(connections).toEqual([false]);
    expect(FakeEventSource.opened).toHaveLength(1);
    vi.advanceTimersByTime(1000);
    expect(FakeEventSource.opened).toHaveLength(2);

    // Second failure backs off further rather than hammering the sidecar.
    FakeEventSource.opened[1].onerror?.();
    vi.advanceTimersByTime(1000);
    expect(FakeEventSource.opened).toHaveLength(2);
    vi.advanceTimersByTime(1000);
    expect(FakeEventSource.opened).toHaveLength(3);
  });

  test('close() stops both the stream and any pending reconnect', () => {
    const stream = createQueueStream('/queue/events', {
      onFrame: () => {},
      EventSourceCtor: /** @type {any} */ (FakeEventSource),
    });
    FakeEventSource.opened[0].onerror?.();
    stream.close();
    vi.advanceTimersByTime(60000);
    expect(FakeEventSource.opened).toHaveLength(1);
  });

  test('reconnect() dials again now, skipping the backoff wait, from the first step', () => {
    const stream = createQueueStream('/queue/events', {
      onFrame: () => {},
      EventSourceCtor: /** @type {any} */ (FakeEventSource),
    });
    // Two failures: the next dial would wait 2 s.
    FakeEventSource.opened[0].onerror?.();
    vi.advanceTimersByTime(1000);
    FakeEventSource.opened[1].onerror?.();

    stream.reconnect();
    expect(FakeEventSource.opened).toHaveLength(3);
    // The pending backoff dial was cancelled, not added to the Retry's.
    vi.advanceTimersByTime(60000);
    expect(FakeEventSource.opened).toHaveLength(3);
    // A failure after the Retry waits the first step again.
    FakeEventSource.opened[2].onerror?.();
    vi.advanceTimersByTime(1000);
    expect(FakeEventSource.opened).toHaveLength(4);
  });

  test('reconnect() closes the source it replaces, and does nothing once closed', () => {
    const stream = createQueueStream('/queue/events', {
      onFrame: () => {},
      EventSourceCtor: /** @type {any} */ (FakeEventSource),
    });
    stream.reconnect();
    expect(FakeEventSource.opened[0].closed).toBe(true);
    expect(FakeEventSource.opened).toHaveLength(2);
    stream.close();
    stream.reconnect();
    expect(FakeEventSource.opened).toHaveLength(2);
  });
});

// ---------------------------------------------------------------------------
// Results half — pure helpers
// ---------------------------------------------------------------------------

describe('results helpers', () => {
  test('a stopped run is a warning, not an error — an operator halted it', () => {
    expect(badgeToneForStatus('completed')).toBe('ok');
    expect(badgeToneForStatus('running')).toBe('info');
    expect(badgeToneForStatus('stopped')).toBe('warn');
    expect(badgeToneForStatus('error')).toBe('err');
  });

  test('run meta omits absent fields instead of fabricating them', () => {
    expect(runMetaParts({ id: 'r1', status: 'pending' })).toEqual([['status', 'pending']]);
    const parts = runMetaParts({
      id: 'r1',
      status: 'running',
      plan_name: 'orm',
      run_uid: 'uid-9',
      progress: { rows_seen: 2, expected_points: null, fraction: null, complete: false },
    });
    expect(parts).toContainEqual(['plan', 'orm']);
    expect(parts).toContainEqual(['progress', '2 points so far']);
    expect(parts).toContainEqual(['run uid', 'uid-9']);
  });

  test('cells render missing values as a dash and trim float noise', () => {
    expect(formatCell(null)).toBe('—');
    expect(formatCell(undefined)).toBe('—');
    expect(formatCell(0.1 + 0.2)).toBe('0.3');
    expect(formatCell('ok')).toBe('ok');
  });

  test('partial data outranks a terminal status when deciding to keep polling', () => {
    expect(shouldKeepPolling('running', false)).toBe(true);
    expect(shouldKeepPolling('completed', false)).toBe(false);
    // Including for a run the manager has rotated away: the record is gone but
    // the durable store is still filling in, and that is what the table shows.
    expect(shouldKeepPolling('completed', true)).toBe(true);
    expect(shouldKeepPolling('stopped', true)).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// Results half — the view, against a real element bag
// ---------------------------------------------------------------------------

describe('formatCell', () => {
  test('an array cell reads as its length and range', () => {
    expect(formatCell([3, 0.1 + 0.2, 812, -1])).toBe('[4] -1 … 812');
    // A nested cell counts its own elements, skipping what is not a finite number.
    expect(
      formatCell([
        [1, NaN],
        [null, 7],
      ])
    ).toBe('[4] 1 … 7');
  });

  test('an array cell with no finite number reads as its length', () => {
    expect(formatCell([])).toBe('[0]');
    expect(formatCell([null, 'x', Infinity])).toBe('[3]');
  });

  test('a refused cell reads as refused and its reason', () => {
    expect(formatCell({ refused: 'not text' })).toBe('refused: not text');
  });
});

describe('createResultsView', () => {
  function mountElements() {
    document.body.innerHTML = `
      <span id="run-status-badge" hidden></span>
      <p id="run-meta" hidden></p>
      <p id="run-note" hidden></p>
      <div id="results-empty"></div>
      <div id="figure-card" hidden>
        <p id="figure-note" hidden></p><div id="figure-panels"></div>
      </div>
      <div id="data-card" hidden>
        <div>
          <details id="table-details"><summary><span id="table-summary-count"></span></summary>
            <table><thead><tr id="table-head-row"></tr></thead><tbody id="table-body"></tbody></table>
            <div id="cell-plot" hidden>
              <div>
                <button type="button" id="cell-plot-prev">‹ Previous row</button>
                <button type="button" id="cell-plot-next">Next row ›</button>
                <button type="button" id="cell-plot-close">Close</button>
              </div>
              <div id="cell-plot-panels"></div>
            </div>
            <p id="table-note"></p>
          </details>
          <button type="button" id="export-btn">Export CSV</button>
        </div>
        <p id="export-note" hidden></p>
      </div>
      <button type="button" id="run-remove-btn" hidden>Remove from history</button>`;
    /** @param {string} id */
    const byId = (id) => /** @type {any} */ (document.getElementById(id));
    return {
      statusBadge: byId('run-status-badge'),
      meta: byId('run-meta'),
      note: byId('run-note'),
      emptyState: byId('results-empty'),
      tableCard: byId('data-card'),
      tableDetails: byId('table-details'),
      tableSummaryCount: byId('table-summary-count'),
      tableNote: byId('table-note'),
      tableHeadRow: byId('table-head-row'),
      tableBody: byId('table-body'),
      exportButton: byId('export-btn'),
      exportNote: byId('export-note'),
      figureCard: byId('figure-card'),
      figurePanels: byId('figure-panels'),
      figureNote: byId('figure-note'),
      removeButton: byId('run-remove-btn'),
      cellPlot: byId('cell-plot'),
      cellPlotPanels: byId('cell-plot-panels'),
      cellPlotPrev: byId('cell-plot-prev'),
      cellPlotNext: byId('cell-plot-next'),
      cellPlotClose: byId('cell-plot-close'),
    };
  }

  /**
   * `routes` is read on every call rather than captured, so a test can swap a
   * route between poll ticks — which is the only way to drive "this tick
   * failed, the last one did not".
   *
   * @param {Record<string, {status: number, body: any}>} routes
   */
  function stubFetch(routes) {
    return vi.fn(async (/** @type {string} */ url) => {
      const route = routes[url];
      if (!route) throw new Error(`unstubbed ${url}`);
      return {
        ok: route.status >= 200 && route.status < 300,
        status: route.status,
        json: async () => route.body,
      };
    });
  }

  const DATA = {
    run_uid: null,
    columns: [
      { name: 'time', unit: null },
      { name: 'signal', unit: null },
    ],
    rows: [
      [1, 10],
      [2, 20],
    ],
    row_count: 2,
    truncated: false,
  };

  /**
   * What `GET /runs/{id}/figure` serves: a bare `Figure`, no wrapper. Typed
   * against the renderer's own wire typedef so a fixture that drifts from the
   * bridge's shape fails typecheck rather than quietly testing a fiction.
   *
   * @type {import('../../../src/osprey/interfaces/bluesky_web/panels/bluesky/figure-renderer.js').Figure}
   */
  const FIGURE = {
    panels: [
      {
        title: 'signal',
        x_label: 'time',
        y_label: 'signal',
        x_units: 's',
        y_units: 'counts',
        x_columns: { names: ['time'], per: [] },
        y_columns: { names: ['signal'], per: [] },
        annotations: [],
        mark: {
          kind: 'lines',
          series: [
            {
              label: 'signal',
              points: [
                { x: 1, y: 10 },
                { x: 2, y: 20 },
              ],
              decimated: false,
              source_points: 2,
            },
          ],
          decimated: false,
          source_points: 2,
        },
      },
    ],
    partial: false,
    source: 'live',
    reason: null,
  };

  /** @type {ReturnType<typeof createResultsView>|undefined} */
  let view;

  afterEach(() => {
    if (view) view.destroy();
    view = undefined;
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  test('following nothing shows the empty state and issues no request', async () => {
    const fetchMock = stubFetch({});
    vi.stubGlobal('fetch', fetchMock);
    view = createResultsView({ api: (p) => p, elements: mountElements() });
    view.follow(null);
    expect(fetchMock).not.toHaveBeenCalled();
    expect(view.currentRunId()).toBeNull();
  });

  test('a completed run renders its record, its raw table, and its figure', async () => {
    vi.stubGlobal(
      'fetch',
      stubFetch({
        '/runs/r1': { status: 200, body: { id: 'r1', status: 'completed', plan_name: 'orm' } },
        '/runs/r1/data': { status: 200, body: DATA },
        '/runs/r1/figure': { status: 200, body: FIGURE },
      })
    );
    const elements = mountElements();
    view = createResultsView({ api: (p) => p, elements });
    view.follow('r1');
    await vi.waitFor(() => expect(elements.tableCard.hidden).toBe(false));

    expect(elements.statusBadge.textContent).toBe('completed');
    expect(elements.meta.textContent).toContain('orm');
    expect(elements.tableBody.querySelectorAll('tr')).toHaveLength(2);
    expect(elements.tableSummaryCount.textContent).toBe('2 rows');
    // Nothing was withheld, so there is no preview caveat to print.
    expect(elements.tableNote.hidden).toBe(true);

    // The figure is drawn by the renderer, into the container this view hands
    // it — one section per panel, plus the provenance line.
    expect(elements.figureCard.hidden).toBe(false);
    expect(elements.figurePanels.querySelectorAll('.figure-panel')).toHaveLength(1);
    expect(elements.figureNote.hidden).toBe(false);
    expect(elements.figureNote.textContent).toContain('live data');
  });

  test('a table header states the unit the run declares for its column', async () => {
    vi.stubGlobal(
      'fetch',
      stubFetch({
        '/runs/r1': { status: 200, body: { id: 'r1', status: 'completed', plan_name: 'scan' } },
        '/runs/r1/data': {
          status: 200,
          body: {
            ...DATA,
            columns: [
              { name: 'time', unit: null },
              { name: 'signal', unit: 'mm' },
            ],
          },
        },
        '/runs/r1/figure': { status: 200, body: FIGURE },
      })
    );
    const elements = mountElements();
    view = createResultsView({ api: (p) => p, elements });
    view.follow('r1');
    await vi.waitFor(() => expect(elements.tableCard.hidden).toBe(false));

    const [time, signal] = elements.tableHeadRow.querySelectorAll('th');
    expect(time.textContent).toBe('time');
    expect(time.querySelector('span')).toBeNull();
    expect(signal.querySelector('span.muted').textContent).toBe('(mm)');
    expect(signal.textContent).toBe('signal (mm)');
  });

  test("a table header states an array column's declared shape", async () => {
    vi.stubGlobal(
      'fetch',
      stubFetch({
        '/runs/r1': { status: 200, body: { id: 'r1', status: 'completed', plan_name: 'scan' } },
        '/runs/r1/data': {
          status: 200,
          body: {
            ...DATA,
            columns: [
              { name: 'time', unit: null, shape: [] },
              { name: 'det_wave', unit: 'counts', shape: [1024] },
              { name: 'image', unit: null, shape: [2, 3] },
              { name: 'other', unit: null, shape: null },
            ],
          },
        },
        '/runs/r1/figure': { status: 200, body: FIGURE },
      })
    );
    const elements = mountElements();
    view = createResultsView({ api: (p) => p, elements });
    view.follow('r1');
    await vi.waitFor(() => expect(elements.tableCard.hidden).toBe(false));

    const [time, wave, image, other] = elements.tableHeadRow.querySelectorAll('th');
    expect(time.textContent).toBe('time');
    expect(wave.textContent).toBe('det_wave (counts) [1024]');
    expect(wave.querySelectorAll('span.muted')[1].textContent).toBe('[1024]');
    expect(image.textContent).toBe('image [2, 3]');
    expect(other.textContent).toBe('other');
  });

  test('"Remove from history" is offered for a finished run only, and hands the id up', async () => {
    const routes = {
      '/runs/r1': { status: 200, body: { id: 'r1', status: 'completed', plan_name: 'orm' } },
      '/runs/r1/data': { status: 200, body: DATA },
      '/runs/r1/figure': { status: 200, body: FIGURE },
      '/runs/r2': { status: 200, body: { id: 'r2', status: 'running' } },
      '/runs/r2/data': { status: 200, body: { ...DATA, partial: true } },
      '/runs/r2/figure': { status: 200, body: { ...FIGURE, partial: true } },
    };
    vi.stubGlobal('fetch', stubFetch(routes));
    const elements = mountElements();
    /** @type {string[]} */
    const removed = [];
    view = createResultsView({ api: (p) => p, elements, onRemove: (id) => removed.push(id) });

    view.follow('r1');
    await vi.waitFor(() => expect(elements.removeButton.hidden).toBe(false));
    elements.removeButton.click();
    expect(removed).toEqual(['r1']);

    // A running run is halted, not removed: the button stays away.
    view.follow('r2');
    expect(elements.removeButton.hidden).toBe(true);
    await vi.waitFor(() => expect(elements.statusBadge.textContent).toBe('running'));
    expect(elements.removeButton.hidden).toBe(true);

    // Nothing selected: nothing to remove.
    view.follow(null);
    expect(elements.removeButton.hidden).toBe(true);
    elements.removeButton.click();
    expect(removed).toEqual(['r1']);
  });

  test('a default figure carries its reason and is drawn like any other', async () => {
    // A `reason` means the bridge could not run the plan's own render() and
    // plotted the raw columns instead. That is a fallback VIEW, not an error
    // state: nothing about it may be styled or hidden as a failure.
    vi.stubGlobal(
      'fetch',
      stubFetch({
        '/runs/r1': { status: 200, body: { id: 'r1', status: 'completed' } },
        '/runs/r1/data': { status: 200, body: DATA },
        '/runs/r1/figure': { status: 200, body: { ...FIGURE, reason: 'no_render' } },
      })
    );
    const elements = mountElements();
    view = createResultsView({ api: (p) => p, elements });
    view.follow('r1');
    await vi.waitFor(() => expect(elements.figureCard.hidden).toBe(false));

    expect(elements.figurePanels.querySelectorAll('.figure-panel')).toHaveLength(1);
    // The renderer humanizes the wire vocabulary — `no_render` reads as
    // "no render" — but it never drops the reason.
    expect(elements.figureNote.textContent).toContain('no render');
    expect(elements.emptyState.classList.contains('error')).toBe(false);
  });

  test('a settled run re-draws its figure on a theme change, with no poll tick', async () => {
    // The reason `lastFigure` is retained at all: a settled run has STOPPED
    // polling, so nothing else will ever redraw it. Without this, flipping to
    // light mode would leave a finished run in the dark palette until the
    // operator picked another run.
    const fetchMock = stubFetch({
      '/runs/r1': { status: 200, body: { id: 'r1', status: 'completed' } },
      '/runs/r1/data': { status: 200, body: DATA },
      '/runs/r1/figure': { status: 200, body: FIGURE },
    });
    vi.stubGlobal('fetch', fetchMock);
    const elements = mountElements();
    view = createResultsView({ api: (p) => p, elements });
    view.follow('r1');
    await vi.waitFor(() => expect(elements.figureCard.hidden).toBe(false));

    const drawn = elements.figurePanels.querySelector('.figure-panel');
    const callsBefore = fetchMock.mock.calls.length;

    setTheme('light');

    // The renderer replaces the container's children wholesale, so a new node
    // in place of the old one IS the re-render — and no request was made to
    // get it.
    const redrawn = elements.figurePanels.querySelector('.figure-panel');
    expect(redrawn).not.toBeNull();
    expect(redrawn).not.toBe(drawn);
    expect(fetchMock.mock.calls.length).toBe(callsBefore);
  });

  test('the theme subscription is released on destroy', async () => {
    vi.stubGlobal(
      'fetch',
      stubFetch({
        '/runs/r1': { status: 200, body: { id: 'r1', status: 'completed' } },
        '/runs/r1/data': { status: 200, body: DATA },
        '/runs/r1/figure': { status: 200, body: FIGURE },
      })
    );
    const elements = mountElements();
    view = createResultsView({ api: (p) => p, elements });
    view.follow('r1');
    await vi.waitFor(() => expect(elements.figureCard.hidden).toBe(false));

    view.destroy();
    view = undefined;
    const drawn = elements.figurePanels.querySelector('.figure-panel');
    setTheme('dark');
    // A destroyed view still holding a live subscription would keep drawing
    // into a container the panel has moved on from.
    expect(elements.figurePanels.querySelector('.figure-panel')).toBe(drawn);
  });

  test('a run the manager has rotated away still shows its stored data', async () => {
    // Documented and correct, not a gap: `GET /runs/{id}` 404s once the
    // manager forgets the item, while its data stays durable in Tiled.
    vi.stubGlobal(
      'fetch',
      stubFetch({
        '/runs/old': { status: 404, body: { detail: "unknown run 'old'" } },
        '/runs/old/data': { status: 200, body: DATA },
        '/runs/old/figure': { status: 200, body: { ...FIGURE, source: 'tiled' } },
      })
    );
    const elements = mountElements();
    view = createResultsView({ api: (p) => p, elements });
    view.follow('old');
    await vi.waitFor(() => expect(elements.tableCard.hidden).toBe(false));

    expect(elements.figureCard.hidden).toBe(false);
    expect(elements.note.hidden).toBe(false);
    expect(elements.note.textContent).toContain('no longer in the queue');
    expect(elements.statusBadge.hidden).toBe(true);
  });

  test('a run with a record but no data yet is not reported as an error', async () => {
    // The bridge-restart case: a still-executing run has no live buffer and
    // nothing in Tiled yet, so 404 on data mid-run is correct.
    vi.stubGlobal(
      'fetch',
      stubFetch({
        '/runs/r2': { status: 200, body: { id: 'r2', status: 'running' } },
        '/runs/r2/data': { status: 404, body: { detail: "unknown run 'r2'" } },
        '/runs/r2/figure': { status: 404, body: { detail: "unknown run 'r2'" } },
      })
    );
    const elements = mountElements();
    view = createResultsView({ api: (p) => p, elements });
    view.follow('r2');
    await vi.waitFor(() => expect(elements.emptyState.textContent).toContain('No data recorded'));
    expect(elements.emptyState.classList.contains('error')).toBe(false);
    expect(elements.statusBadge.textContent).toBe('running');
    // A figure 404 is the same "neither source knows this run" as a data 404;
    // there is nothing to draw, so the card stays away.
    expect(elements.figureCard.hidden).toBe(true);
  });

  test('a transient figure failure leaves the last good figure on screen', async () => {
    // Mirrors what the table already does with its last good rows. A 502 is
    // the bridge restarting mid-run — the figure it served a second ago is
    // still the best thing the operator can be shown.
    vi.useFakeTimers();
    /** @type {Record<string, {status: number, body: any}>} */
    const routes = {
      '/runs/r1': { status: 200, body: { id: 'r1', status: 'running' } },
      '/runs/r1/data': { status: 200, body: { ...DATA, partial: true } },
      '/runs/r1/figure': { status: 200, body: { ...FIGURE, partial: true } },
    };
    vi.stubGlobal('fetch', stubFetch(routes));
    const elements = mountElements();
    view = createResultsView({ api: (p) => p, elements });
    view.follow('r1');

    await vi.advanceTimersByTimeAsync(0);
    expect(elements.figurePanels.querySelectorAll('.figure-panel')).toHaveLength(1);

    routes['/runs/r1/figure'] = { status: 502, body: { detail: 'bluesky bridge unreachable' } };
    await vi.advanceTimersByTimeAsync(1100);

    expect(elements.figureCard.hidden).toBe(false);
    expect(elements.figurePanels.querySelectorAll('.figure-panel')).toHaveLength(1);
  });

  test('an empty figure never replaces a good one', async () => {
    // `source_unavailable` is served as a 200 with no panels: the store could
    // not be read THIS tick, which says nothing about the figure drawn last
    // tick. Blanking here would flicker a settled run away and back.
    vi.useFakeTimers();
    /** @type {Record<string, {status: number, body: any}>} */
    const routes = {
      '/runs/r1': { status: 200, body: { id: 'r1', status: 'running' } },
      '/runs/r1/data': { status: 200, body: { ...DATA, partial: true } },
      '/runs/r1/figure': { status: 200, body: { ...FIGURE, partial: true } },
    };
    vi.stubGlobal('fetch', stubFetch(routes));
    const elements = mountElements();
    view = createResultsView({ api: (p) => p, elements });
    view.follow('r1');

    await vi.advanceTimersByTimeAsync(0);
    expect(elements.figurePanels.querySelectorAll('.figure-panel')).toHaveLength(1);

    routes['/runs/r1/figure'] = {
      status: 200,
      body: { panels: [], partial: true, source: 'tiled', reason: 'source_unavailable' },
    };
    await vi.advanceTimersByTimeAsync(1100);

    expect(elements.figureCard.hidden).toBe(false);
    expect(elements.figurePanels.querySelectorAll('.figure-panel')).toHaveLength(1);
  });

  test('a 200 that is not a figure is transient, and never kills the poll tick', async () => {
    // What a misconfigured proxy answering for the bridge looks like. The
    // figure read shares its tick with the record and table reads, so a body
    // this view cannot parse must not throw: that would take the whole tick
    // down and freeze the panel with no visible reason.
    vi.useFakeTimers();
    /** @type {Record<string, {status: number, body: any}>} */
    const routes = {
      '/runs/r1': { status: 200, body: { id: 'r1', status: 'running' } },
      '/runs/r1/data': { status: 200, body: { ...DATA, partial: true } },
      '/runs/r1/figure': { status: 200, body: { ...FIGURE, partial: true } },
    };
    const fetchMock = stubFetch(routes);
    vi.stubGlobal('fetch', fetchMock);
    const elements = mountElements();
    view = createResultsView({ api: (p) => p, elements });
    view.follow('r1');

    await vi.advanceTimersByTimeAsync(0);
    routes['/runs/r1/figure'] = { status: 200, body: [] };
    await vi.advanceTimersByTimeAsync(1100);

    // A tick beyond the bad one, because the bad tick's own requests go out
    // before its body is read — counting them would prove nothing.
    const afterBadPoll = fetchMock.mock.calls.length;
    await vi.advanceTimersByTimeAsync(1100);
    expect(fetchMock.mock.calls.length).toBeGreaterThan(afterBadPoll);

    // Table still updating, last good figure still drawn.
    expect(elements.tableCard.hidden).toBe(false);
    expect(elements.figurePanels.querySelectorAll('.figure-panel')).toHaveLength(1);
  });

  test('a null record body mid-poll keeps the tick alive and holds the table', async () => {
    // The read proxy's `safe_json` relays a null body on a 200, so every read
    // in this tick can arrive as 200 + null. Unchecked, `body.status` would
    // throw and abandon the tick — no reschedule, and the activity marker
    // stuck on with nothing on screen to explain it.
    vi.useFakeTimers();
    /** @type {Record<string, {status: number, body: any}>} */
    const routes = {
      '/runs/r1': { status: 200, body: { id: 'r1', status: 'running' } },
      '/runs/r1/data': { status: 200, body: { ...DATA, partial: true } },
      '/runs/r1/figure': { status: 200, body: { ...FIGURE, partial: true } },
    };
    const fetchMock = stubFetch(routes);
    vi.stubGlobal('fetch', fetchMock);
    const elements = mountElements();
    view = createResultsView({ api: (p) => p, elements });
    view.follow('r1');

    await vi.advanceTimersByTimeAsync(0);
    routes['/runs/r1'] = { status: 200, body: null };
    await vi.advanceTimersByTimeAsync(1100);

    // The tick that SAW the null body has to have rescheduled itself. Counting
    // requests right after it would prove nothing — its own three requests go
    // out before the body is ever read, so that count rises even when the tick
    // then dies. Only a further tick proves it survived.
    const afterBadPoll = fetchMock.mock.calls.length;
    await vi.advanceTimersByTimeAsync(1100);
    expect(fetchMock.mock.calls.length).toBeGreaterThan(afterBadPoll);

    expect(elements.note.textContent).toContain('Could not load the run record');
    // And the halves that DID answer are still on screen.
    expect(elements.tableCard.hidden).toBe(false);
    expect(elements.tableBody.querySelectorAll('tr')).toHaveLength(2);
    expect(elements.figurePanels.querySelectorAll('.figure-panel')).toHaveLength(1);
  });

  test('a null data body mid-poll keeps the tick alive and holds the last rows', async () => {
    // Same hazard on the table's read: `renderTable` walks `columns` and
    // `rows`, so a body with neither is transient, and transient means the
    // last good window stays where the operator can still read it.
    vi.useFakeTimers();
    /** @type {Record<string, {status: number, body: any}>} */
    const routes = {
      '/runs/r1': { status: 200, body: { id: 'r1', status: 'running' } },
      '/runs/r1/data': { status: 200, body: { ...DATA, partial: true } },
      '/runs/r1/figure': { status: 200, body: { ...FIGURE, partial: true } },
    };
    const fetchMock = stubFetch(routes);
    vi.stubGlobal('fetch', fetchMock);
    const elements = mountElements();
    view = createResultsView({ api: (p) => p, elements });
    view.follow('r1');

    await vi.advanceTimersByTimeAsync(0);
    routes['/runs/r1/data'] = { status: 200, body: null };
    await vi.advanceTimersByTimeAsync(1100);

    // Same reasoning as the record case: only a tick AFTER the bad one proves
    // the bad one rescheduled rather than died.
    const afterBadPoll = fetchMock.mock.calls.length;
    await vi.advanceTimersByTimeAsync(1100);
    expect(fetchMock.mock.calls.length).toBeGreaterThan(afterBadPoll);

    expect(elements.tableCard.hidden).toBe(false);
    expect(elements.tableBody.querySelectorAll('tr')).toHaveLength(2);
    expect(elements.statusBadge.textContent).toBe('running');
    // Not an error state: a read that failed this tick is not a claim that
    // the run went wrong.
    expect(elements.emptyState.hidden).toBe(true);
  });

  test('a run that exists in neither source clears the figure and goes quiet', async () => {
    // The one genuinely terminal case. The banner must not sit over a plot of
    // a run that no longer exists, so whatever was drawn is cleared first —
    // and with nothing left to wait for, the poll stops.
    vi.useFakeTimers();
    const fetchMock = stubFetch({
      '/runs/gone': { status: 404, body: { detail: "unknown run 'gone'" } },
      '/runs/gone/data': { status: 404, body: { detail: "unknown run 'gone'" } },
      '/runs/gone/figure': { status: 404, body: { detail: "unknown run 'gone'" } },
    });
    vi.stubGlobal('fetch', fetchMock);
    const elements = mountElements();
    view = createResultsView({ api: (p) => p, elements });
    view.follow('gone');

    await vi.advanceTimersByTimeAsync(0);
    expect(elements.emptyState.textContent).toContain('No record and no data');
    expect(elements.emptyState.classList.contains('error')).toBe(true);
    expect(elements.figureCard.hidden).toBe(true);

    const afterFirstPoll = fetchMock.mock.calls.length;
    await vi.advanceTimersByTimeAsync(1100);
    expect(fetchMock.mock.calls.length).toBe(afterFirstPoll);
  });

  test('a renderer that throws does not take the poll tick down with it', async () => {
    // A body whose `panels` array is well-formed but whose contents are not
    // gets past the wire check and reaches the renderer. Containing the throw
    // here is what keeps the record and table reads — which share this tick —
    // alive, and the tab's activity marker honest.
    vi.useFakeTimers();
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => {});
    /** @type {Record<string, {status: number, body: any}>} */
    const routes = {
      '/runs/r1': { status: 200, body: { id: 'r1', status: 'running' } },
      '/runs/r1/data': { status: 200, body: { ...DATA, partial: true } },
      '/runs/r1/figure': { status: 200, body: { ...FIGURE, panels: [{ nonsense: true }] } },
    };
    const fetchMock = stubFetch(routes);
    vi.stubGlobal('fetch', fetchMock);
    const elements = mountElements();
    view = createResultsView({ api: (p) => p, elements });
    view.follow('r1');

    await vi.advanceTimersByTimeAsync(0);
    const afterBadPoll = fetchMock.mock.calls.length;
    await vi.advanceTimersByTimeAsync(1100);

    // The first tick already hit the throwing panel, so a further tick is what
    // proves the throw was contained rather than fatal.
    expect(fetchMock.mock.calls.length).toBeGreaterThan(afterBadPoll);
    expect(elements.tableCard.hidden).toBe(false);
    // Named specifically, because the theme bridges also log to console.error
    // in this environment (no stylesheet, so the sentinel token reads empty) —
    // a bare "was called" assertion here would pass without a throw at all.
    expect(consoleError).toHaveBeenCalledWith(
      'osprey bluesky results: the figure renderer threw',
      expect.any(Error)
    );
    // And the draw genuinely failed: the card was never revealed.
    expect(elements.figureCard.hidden).toBe(true);
    consoleError.mockRestore();
  });

  test('a run whose figure is still partial keeps polling after its data settles', async () => {
    // The Tiled-served case the bridge documents: a run with no stop document
    // reports `partial: true` on the figure even once its record reads
    // terminal and its data window looks settled. Either half still filling in
    // has to keep the poll alive.
    vi.useFakeTimers();
    const fetchMock = stubFetch({
      '/runs/r1': { status: 200, body: { id: 'r1', status: 'completed' } },
      '/runs/r1/data': { status: 200, body: DATA },
      '/runs/r1/figure': { status: 200, body: { ...FIGURE, partial: true, source: 'tiled' } },
    });
    vi.stubGlobal('fetch', fetchMock);
    view = createResultsView({ api: (p) => p, elements: mountElements() });
    view.follow('r1');

    await vi.advanceTimersByTimeAsync(0);
    const afterFirstPoll = fetchMock.mock.calls.length;
    expect(afterFirstPoll).toBe(3);

    await vi.advanceTimersByTimeAsync(1100);
    expect(fetchMock.mock.calls.length).toBeGreaterThan(afterFirstPoll);
  });

  test('a rotated-away run whose data is still partial keeps polling', async () => {
    // The record 404s (the manager forgot it) while the durable store is still
    // filling in. The absent record says nothing about whether the data has
    // settled, so `partial: true` alone must keep the poll alive.
    vi.useFakeTimers();
    const fetchMock = stubFetch({
      '/runs/old': { status: 404, body: { detail: "unknown run 'old'" } },
      '/runs/old/data': { status: 200, body: { ...DATA, partial: true } },
      // Settled, so the data half alone is what keeps this alive.
      '/runs/old/figure': { status: 200, body: { ...FIGURE, source: 'tiled' } },
    });
    vi.stubGlobal('fetch', fetchMock);
    view = createResultsView({ api: (p) => p, elements: mountElements() });
    view.follow('old');

    await vi.advanceTimersByTimeAsync(0);
    const afterFirstPoll = fetchMock.mock.calls.length;
    expect(afterFirstPoll).toBe(3);

    await vi.advanceTimersByTimeAsync(1100);
    expect(fetchMock.mock.calls.length).toBeGreaterThan(afterFirstPoll);
  });

  test('a settled rotated-away run stops polling', async () => {
    // The negative control for both tests above: with neither half reporting
    // `partial`, a 404 record is the end of the story and the panel must go
    // quiet.
    vi.useFakeTimers();
    const fetchMock = stubFetch({
      '/runs/old': { status: 404, body: { detail: "unknown run 'old'" } },
      '/runs/old/data': { status: 200, body: DATA },
      '/runs/old/figure': { status: 200, body: { ...FIGURE, source: 'tiled' } },
    });
    vi.stubGlobal('fetch', fetchMock);
    view = createResultsView({ api: (p) => p, elements: mountElements() });
    view.follow('old');

    await vi.advanceTimersByTimeAsync(0);
    const afterFirstPoll = fetchMock.mock.calls.length;
    await vi.advanceTimersByTimeAsync(5000);
    expect(fetchMock.mock.calls.length).toBe(afterFirstPoll);
  });

  // -------------------------------------------------------------------------
  // The table as a preview, and the export that is the data
  // -------------------------------------------------------------------------

  /** A truncated window: 2 rows on screen out of 4096 the run produced. */
  const BIG_DATA = { ...DATA, row_count: 4096, truncated: true };

  test('a truncated window is labelled a preview and points at the export', async () => {
    // `row_count` is the bridge's true total and `rows.length` is what this
    // window happens to carry. Showing 2 rows under a bare "2 rows" label was
    // the old lie; the count now names the run and the note names the gap.
    vi.stubGlobal(
      'fetch',
      stubFetch({
        '/runs/r1': { status: 200, body: { id: 'r1', status: 'completed', plan_name: 'orm' } },
        '/runs/r1/data': { status: 200, body: BIG_DATA },
        '/runs/r1/figure': { status: 200, body: FIGURE },
      })
    );
    const elements = mountElements();
    view = createResultsView({ api: (p) => p, elements });
    view.follow('r1');
    await vi.waitFor(() => expect(elements.tableCard.hidden).toBe(false));

    expect(elements.tableSummaryCount.textContent).toBe('4,096 rows');
    expect(elements.tableNote.hidden).toBe(false);
    expect(elements.tableNote.textContent).toContain('showing 2 of 4,096');
    expect(elements.tableNote.textContent).toContain('export');
  });

  test('the table stays COLLAPSED by default, and its open state survives a run switch', async () => {
    // The whole point of the redesign: the figure is what a run is for, and a
    // 4,096-row table must not be the first thing on screen. But an operator
    // who deliberately opened it is stepping through runs comparing rows —
    // re-collapsing under them on every selection would be its own bug.
    vi.stubGlobal(
      'fetch',
      stubFetch({
        '/runs/r1': { status: 200, body: { id: 'r1', status: 'completed', plan_name: 'orm' } },
        '/runs/r1/data': { status: 200, body: DATA },
        '/runs/r1/figure': { status: 200, body: FIGURE },
        '/runs/r2': { status: 200, body: { id: 'r2', status: 'completed', plan_name: 'orm' } },
        '/runs/r2/data': { status: 200, body: DATA },
        '/runs/r2/figure': { status: 200, body: FIGURE },
      })
    );
    const elements = mountElements();
    view = createResultsView({ api: (p) => p, elements });
    view.follow('r1');
    await vi.waitFor(() => expect(elements.tableCard.hidden).toBe(false));
    expect(elements.tableDetails.open).toBe(false);

    elements.tableDetails.open = true;
    view.follow('r2');
    await vi.waitFor(() => expect(elements.tableCard.hidden).toBe(false));
    expect(elements.tableDetails.open).toBe(true);
  });

  test('exporting fetches the FULL run, not the preview window on screen', async () => {
    // The table is capped at the bridge's default 100-row window. Exporting
    // what is rendered would hand over a silently truncated file — the export
    // has to go back for `row_count` rows.
    const full = {
      ...BIG_DATA,
      rows: Array.from({ length: 4096 }, (_, i) => [i, i * 2]),
    };
    vi.stubGlobal(
      'fetch',
      stubFetch({
        '/runs/r1': {
          status: 200,
          body: { id: 'r1', status: 'completed', plan_name: 'grid_scan' },
        },
        '/runs/r1/data': { status: 200, body: BIG_DATA },
        '/runs/r1/figure': { status: 200, body: FIGURE },
        '/runs/r1/data?max_rows=4096': { status: 200, body: full },
      })
    );
    /** @type {Array<{filename: string, text: string}>} */
    const written = [];
    const saveFile = vi.fn(async (/** @type {string} */ filename, /** @type {string} */ text) => {
      written.push({ filename, text });
      return { saved: true, method: /** @type {const} */ ('picker') };
    });
    const elements = mountElements();
    view = createResultsView({ api: (p) => p, elements, saveFile });
    view.follow('r1');
    await vi.waitFor(() => expect(elements.tableCard.hidden).toBe(false));
    expect(elements.tableBody.querySelectorAll('tr')).toHaveLength(2);

    elements.exportButton.click();
    await vi.waitFor(() => expect(written).toHaveLength(1));

    const saved = written[0];
    expect(saved.filename).toBe('grid_scan-r1.csv');
    // Header + 4096 data rows, not the 2 the table is showing.
    expect(saved.text.trimEnd().split('\r\n')).toHaveLength(4097);
    expect(saved.text.startsWith('time,signal\r\n0,0\r\n')).toBe(true);
    expect(elements.exportNote.textContent).toContain('4,096 rows');
    expect(elements.exportNote.classList.contains('error')).toBe(false);
  });

  test('a download fallback says WHERE the file went', async () => {
    // On a browser with no save dialog the file can only land in Downloads.
    // "Saved" alone would leave the operator hunting for it.
    vi.stubGlobal(
      'fetch',
      stubFetch({
        '/runs/r1': { status: 200, body: { id: 'r1', status: 'completed', plan_name: 'orm' } },
        '/runs/r1/data': { status: 200, body: DATA },
        '/runs/r1/figure': { status: 200, body: FIGURE },
        '/runs/r1/data?max_rows=2': { status: 200, body: DATA },
      })
    );
    const saveFile = vi.fn(async () => ({
      saved: true,
      method: /** @type {const} */ ('download'),
    }));
    const elements = mountElements();
    view = createResultsView({ api: (p) => p, elements, saveFile });
    view.follow('r1');
    await vi.waitFor(() => expect(elements.tableCard.hidden).toBe(false));

    elements.exportButton.click();
    await vi.waitFor(() => expect(elements.exportNote.hidden).toBe(false));
    expect(elements.exportNote.textContent).toContain('Downloads');
  });

  test('cancelling the save leaves no claim that anything was written', async () => {
    vi.stubGlobal(
      'fetch',
      stubFetch({
        '/runs/r1': { status: 200, body: { id: 'r1', status: 'completed', plan_name: 'orm' } },
        '/runs/r1/data': { status: 200, body: DATA },
        '/runs/r1/figure': { status: 200, body: FIGURE },
        '/runs/r1/data?max_rows=2': { status: 200, body: DATA },
      })
    );
    const saveFile = vi.fn(async () => ({ saved: false, method: /** @type {const} */ ('picker') }));
    const elements = mountElements();
    view = createResultsView({ api: (p) => p, elements, saveFile });
    view.follow('r1');
    await vi.waitFor(() => expect(elements.tableCard.hidden).toBe(false));

    elements.exportButton.click();
    await vi.waitFor(() => expect(elements.exportButton.disabled).toBe(false));
    expect(elements.exportNote.hidden).toBe(true);
  });

  test('an export the bridge cannot fully serve says so instead of pretending', async () => {
    // `live_rows` caps stored rows per run, and Tiled can be rotated. When the
    // full fetch comes back short of `row_count`, the file is still worth
    // having — but calling it the run's data would be a lie.
    const short = {
      ...BIG_DATA,
      rows: Array.from({ length: 1000 }, (_, i) => [i, i * 2]),
      row_count: 4096,
    };
    vi.stubGlobal(
      'fetch',
      stubFetch({
        '/runs/r1': { status: 200, body: { id: 'r1', status: 'completed', plan_name: 'orm' } },
        '/runs/r1/data': { status: 200, body: BIG_DATA },
        '/runs/r1/figure': { status: 200, body: FIGURE },
        '/runs/r1/data?max_rows=4096': { status: 200, body: short },
      })
    );
    const saveFile = vi.fn(async () => ({ saved: true, method: /** @type {const} */ ('picker') }));
    const elements = mountElements();
    view = createResultsView({ api: (p) => p, elements, saveFile });
    view.follow('r1');
    await vi.waitFor(() => expect(elements.tableCard.hidden).toBe(false));

    elements.exportButton.click();
    await vi.waitFor(() => expect(elements.exportNote.hidden).toBe(false));
    expect(elements.exportNote.textContent).toContain('1,000 of 4,096');
    expect(elements.exportNote.textContent).toContain('no longer stored');
  });

  test('a failed export reports the failure and leaves the button usable', async () => {
    vi.stubGlobal(
      'fetch',
      stubFetch({
        '/runs/r1': { status: 200, body: { id: 'r1', status: 'completed', plan_name: 'orm' } },
        '/runs/r1/data': { status: 200, body: DATA },
        '/runs/r1/figure': { status: 200, body: FIGURE },
        '/runs/r1/data?max_rows=2': { status: 502, body: { detail: 'bridge unreachable' } },
      })
    );
    const saveFile = vi.fn(async () => ({ saved: true, method: /** @type {const} */ ('picker') }));
    const elements = mountElements();
    view = createResultsView({ api: (p) => p, elements, saveFile });
    view.follow('r1');
    await vi.waitFor(() => expect(elements.tableCard.hidden).toBe(false));

    elements.exportButton.click();
    await vi.waitFor(() => expect(elements.exportNote.hidden).toBe(false));

    expect(saveFile).not.toHaveBeenCalled();
    expect(elements.exportNote.textContent).toContain('Could not export');
    expect(elements.exportNote.classList.contains('error')).toBe(true);
    // A transient bridge failure must not disarm the control permanently.
    expect(elements.exportButton.disabled).toBe(false);
  });

  /** A run recording a scalar and a 4-element array per row. */
  const ARRAY_DATA = {
    run_uid: null,
    columns: [
      { name: 'counts', unit: null, shape: null },
      { name: 'spec', unit: 'counts', shape: [4] },
    ],
    rows: [
      [812, [0, 1, 5, 2]],
      [790, [0, 3, 1, 0]],
      [801, [1, 2, 4, null]],
    ],
    row_count: 3,
    truncated: false,
  };

  /**
   * The array cells of the rendered table, row by row.
   *
   * @param {ReturnType<typeof mountElements>} elements
   * @returns {HTMLButtonElement[]}
   */
  const arrayCells = (elements) =>
    Array.from(elements.tableBody.querySelectorAll('button.array-cell'));

  /** @param {ReturnType<typeof mountElements>} elements */
  const cellPlotTitle = (elements) =>
    elements.cellPlotPanels.querySelector('.figure-panel-title')?.textContent ?? null;

  /**
   * @param {Record<string, {status: number, body: any}>} [extra]
   */
  async function showArrayRun(extra = {}) {
    vi.stubGlobal(
      'fetch',
      stubFetch({
        '/runs/r1': { status: 200, body: { id: 'r1', status: 'completed', plan_name: 'count' } },
        '/runs/r1/data': { status: 200, body: ARRAY_DATA },
        '/runs/r1/figure': { status: 200, body: FIGURE },
        ...extra,
      })
    );
    const elements = mountElements();
    view = createResultsView({ api: (p) => p, elements });
    view.follow('r1');
    await vi.waitFor(() => expect(elements.tableCard.hidden).toBe(false));
    return elements;
  }

  test('an array cell shows its summary and a sketch', async () => {
    const elements = await showArrayRun();

    const cells = arrayCells(elements);
    expect(cells).toHaveLength(3);
    expect(cells[0].textContent).toBe('[4] 0 … 5');
    expect(cells[0].querySelector('svg.array-spark polyline')).not.toBeNull();
    expect(cells[0].getAttribute('aria-label')).toBe('Plot spec, row 1');
    expect(cells[0].getAttribute('aria-pressed')).toBe('false');
    expect(elements.cellPlot.hidden).toBe(true);
  });

  test('clicking an array cell plots it under the table', async () => {
    const elements = await showArrayRun();

    arrayCells(elements)[1].click();

    expect(elements.cellPlot.hidden).toBe(false);
    expect(cellPlotTitle(elements)).toBe('spec · row 2 of 3');
    expect(elements.cellPlotPanels.querySelectorAll('.figure-panel')).toHaveLength(1);
    // The cell plot states no provenance: the data window carries no source.
    expect(elements.cellPlotPanels.querySelector('.figure-note')).toBeNull();
    expect(arrayCells(elements).map((cell) => cell.getAttribute('aria-pressed'))).toEqual([
      'false',
      'true',
      'false',
    ]);
  });

  test('clicking the open cell again closes the plot', async () => {
    const elements = await showArrayRun();

    arrayCells(elements)[0].click();
    expect(elements.cellPlot.hidden).toBe(false);
    arrayCells(elements)[0].click();

    expect(elements.cellPlot.hidden).toBe(true);
    expect(arrayCells(elements)[0].getAttribute('aria-pressed')).toBe('false');
  });

  test('previous and next row step the plot and stop at the ends', async () => {
    const elements = await showArrayRun();

    arrayCells(elements)[0].click();
    expect(elements.cellPlotPrev.disabled).toBe(true);
    expect(elements.cellPlotNext.disabled).toBe(false);

    elements.cellPlotNext.click();
    expect(cellPlotTitle(elements)).toBe('spec · row 2 of 3');
    elements.cellPlotNext.click();
    expect(cellPlotTitle(elements)).toBe('spec · row 3 of 3');
    expect(elements.cellPlotNext.disabled).toBe(true);
    expect(arrayCells(elements)[2].getAttribute('aria-pressed')).toBe('true');

    elements.cellPlotPrev.click();
    expect(cellPlotTitle(elements)).toBe('spec · row 2 of 3');
    expect(elements.cellPlotPrev.disabled).toBe(false);

    elements.cellPlotClose.click();
    expect(elements.cellPlot.hidden).toBe(true);
  });

  test('the open plot follows its row across poll ticks', async () => {
    vi.useFakeTimers();
    /** @type {Record<string, {status: number, body: any}>} */
    const routes = {
      '/runs/r1': { status: 200, body: { id: 'r1', status: 'running' } },
      '/runs/r1/data': { status: 200, body: { ...ARRAY_DATA, partial: true } },
      '/runs/r1/figure': { status: 200, body: { ...FIGURE, partial: true } },
    };
    vi.stubGlobal('fetch', stubFetch(routes));
    const elements = mountElements();
    view = createResultsView({ api: (p) => p, elements });
    view.follow('r1');
    await vi.advanceTimersByTimeAsync(0);

    arrayCells(elements)[1].click();
    expect(cellPlotTitle(elements)).toBe('spec · row 2 of 3');

    routes['/runs/r1/data'] = {
      status: 200,
      body: {
        ...ARRAY_DATA,
        rows: [...ARRAY_DATA.rows, [799, [2, 2, 2, 2]]],
        row_count: 4,
        partial: true,
      },
    };
    await vi.advanceTimersByTimeAsync(1100);

    expect(elements.cellPlot.hidden).toBe(false);
    expect(cellPlotTitle(elements)).toBe('spec · row 2 of 4');
    expect(arrayCells(elements)[1].getAttribute('aria-pressed')).toBe('true');

    // A window without the column has no cell to plot, so the pane closes.
    routes['/runs/r1/data'] = { status: 200, body: { ...DATA, partial: true } };
    await vi.advanceTimersByTimeAsync(1100);
    expect(elements.cellPlot.hidden).toBe(true);
  });

  test('following another run closes the plot', async () => {
    const elements = await showArrayRun({
      '/runs/r2': { status: 200, body: { id: 'r2', status: 'completed', plan_name: 'count' } },
      '/runs/r2/data': { status: 200, body: ARRAY_DATA },
      '/runs/r2/figure': { status: 200, body: FIGURE },
    });
    arrayCells(elements)[0].click();
    expect(elements.cellPlot.hidden).toBe(false);

    view?.follow('r2');
    expect(elements.cellPlot.hidden).toBe(true);
    await vi.waitFor(() => expect(elements.tableCard.hidden).toBe(false));

    expect(elements.cellPlot.hidden).toBe(true);
    expect(arrayCells(elements).map((cell) => cell.getAttribute('aria-pressed'))).toEqual([
      'false',
      'false',
      'false',
    ]);
  });

  test('a scalar cell stays plain text with no button', async () => {
    const elements = await showArrayRun();

    const firstCell = elements.tableBody.querySelector('tr td');
    expect(firstCell?.textContent).toBe('812');
    expect(firstCell?.querySelector('button')).toBeNull();
  });

  test('switching runs clears the previous run’s export note', async () => {
    // Otherwise "Saved orm-r1.csv" sits under a different run's figure and
    // reads as a claim about THAT run.
    vi.stubGlobal(
      'fetch',
      stubFetch({
        '/runs/r1': { status: 200, body: { id: 'r1', status: 'completed', plan_name: 'orm' } },
        '/runs/r1/data': { status: 200, body: DATA },
        '/runs/r1/figure': { status: 200, body: FIGURE },
        '/runs/r1/data?max_rows=2': { status: 200, body: DATA },
      })
    );
    const saveFile = vi.fn(async () => ({ saved: true, method: /** @type {const} */ ('picker') }));
    const elements = mountElements();
    view = createResultsView({ api: (p) => p, elements, saveFile });
    view.follow('r1');
    await vi.waitFor(() => expect(elements.tableCard.hidden).toBe(false));
    elements.exportButton.click();
    await vi.waitFor(() => expect(elements.exportNote.hidden).toBe(false));

    view.follow(null);
    expect(elements.exportNote.hidden).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// The emergency abort control
// ---------------------------------------------------------------------------

describe('abortControl', () => {
  /** @param {any} overrides */
  function stateWith(overrides = {}) {
    return { ...createInitialQueueState(), status: summary(), ...overrides };
  }

  test('has no disabled state at all — the shape carries no such key', () => {
    // Same invariant as the stop control, and stronger: this is the ONLY
    // surface that halts a plan already moving hardware. A `disabled` key here
    // is the whole class of bug (C1 on the sibling control) reintroduced.
    const states = [
      createInitialQueueState(),
      stateWith({ runningItem: item() }),
      stateWith({ status: { available: false, reason: 'manager_unreachable' } }),
      stateWith({ status: summary({ manager_state: 'executing_queue' }), runningItem: item() }),
    ];
    for (const state of states) {
      expect(Object.keys(abortControl(state))).toEqual(['note', 'running']);
    }
  });

  test('names the consequence while a plan is running', () => {
    const control = abortControl(stateWith({ runningItem: item() }));
    expect(control.running).toBe(true);
    expect(control.note).toContain('the rest of the running plan is dropped');
    expect(control.note).toContain('one without keeps moving to its target');
    expect(control.note).not.toContain('stays where it is');
  });

  test('an unreadable manager summary says the abort is still sent', () => {
    // The panel's knowledge is one poll stale at best. "Could not read" is
    // exactly when a plan may be under way, so the wording must not imply the
    // control is inert.
    const control = abortControl(
      stateWith({ status: { available: false, reason: 'manager_unreachable' } })
    );
    expect(control.note).toContain('still sent');
  });

  test('no running item still offers the abort, deferring to the bridge', () => {
    const control = abortControl(stateWith({ runningItem: null }));
    expect(control.running).toBe(false);
    expect(control.note).toContain('still sent');
    expect(control.note).toContain('the bridge answers');
  });
});

describe('abort button label and class', () => {
  test('two steps, and the armed note names the act', () => {
    expect(abortButtonLabel(false)).toBe(ABORT_LABEL);
    expect(abortButtonLabel(true)).toBe(CONFIRM_ABORT_LABEL);
    // The armed label is the one word "Confirm" (shared with Clear, and the
    // width floor is sized to it); the act is named by the note that renders
    // on arm, which is where an operator's eye lands anyway.
    const armed = abortControl({
      status: summary({ manager_state: 'executing_queue' }),
      items: [],
      runningItem: item(),
      connected: true,
      frames: 1,
    });
    expect(armed.note?.toLowerCase()).toContain('abort');
  });

  test('the CSS floor on Abort covers its longest label, so Stop cannot move', () => {
    // The toolbar's end is a right-anchored cluster, so a member's position
    // depends only on the widths of the members AFTER it — which makes Abort,
    // the rightmost halt, the thing that positions the plain Stop beside it.
    // panel.css floors #abort-btn at one `ch` per character of its LONGEST
    // label (plus its own padding); a label past the floor pushes the box wider
    // and drags Stop sideways at the moment an operator is choosing between the
    // two halts — and the widened Abort lands on the pixels Stop just vacated,
    // so a click meant for Stop commits the abort. That is the defect the
    // two-step confirm exists to prevent, so the confirm must not reintroduce it.
    //
    // Asserted on the constants against the stylesheet, not rendered geometry:
    // the floor is safe by construction (1ch clears any Latin glyph), the copy
    // and the number are what drift. Stop's own labels are deliberately NOT
    // constrained — it is inboard of Abort, so its width moves nothing but
    // itself.
    const css = readFileSync(
      `${cwd()}/src/osprey/interfaces/bluesky_web/panels/bluesky/panel.css`,
      'utf-8'
    );
    const floor = css.match(/#abort-btn\s*\{[^}]*min-width:\s*(?:calc\(\s*)?(\d+)ch/);
    expect(floor).not.toBeNull();
    if (!floor) throw new Error('unreachable: floor asserted present');
    const longest = Math.max(ABORT_LABEL.length, CONFIRM_ABORT_LABEL.length);
    expect(Number(floor[1])).toBeGreaterThanOrEqual(longest);
  });

  test('the caution class is on the armed step only', () => {
    // At rest this is a halt, and painting a halt as the dangerous action is
    // the inversion the sibling stop control already had to fix.
    expect(abortButtonClass(false)).toBe('osprey-btn');
    expect(abortButtonClass(true)).toBe('osprey-btn confirm');
  });
});

describe('abortSuccessMessage', () => {
  test('leads with the consequence, not a congratulation', () => {
    const message = abortSuccessMessage({ aborted: true, abort_pending: false });
    expect(message).toContain('one without keeps moving to its target');
    expect(message).not.toContain('stopped where it was');
    expect(abortOutcomeTone()).toBe('warn');
  });

  test('relays the manager sentence verbatim when the bridge sent one', () => {
    const message = abortSuccessMessage({ aborted: true, msg: 'RE aborted at point 12' });
    expect(message).toContain('RE aborted at point 12');
  });

  test('a pending abort says the plan may still be running', () => {
    const message = abortSuccessMessage({ aborted: true, abort_pending: true });
    expect(message).toContain('may still be running');
    expect(message).not.toContain('the rest of the running plan was dropped');
  });

  test('a settled abort says the rest of the plan was dropped', () => {
    const message = abortSuccessMessage({ aborted: true, abort_pending: false });
    expect(message).toContain('the rest of the running plan was dropped');
    expect(message).not.toContain('may still be running');
  });

  test('a body with no msg adds no empty trailer', () => {
    expect(abortSuccessMessage({ aborted: true, msg: '   ' })).not.toContain('Manager:');
    expect(abortSuccessMessage(null)).toContain('Abort sent');
  });
});

// ---------------------------------------------------------------------------
// Bundle integrity
// ---------------------------------------------------------------------------

describe('bundle wiring', () => {
  // Resolved from the repo root rather than from `import.meta.url`: under
  // happy-dom the document's origin is `http://localhost`, so a URL relative
  // to this module is not a file path at all. Vitest always runs from the
  // repo root.
  const BUNDLE = `${cwd()}/src/osprey/interfaces/bluesky_web/panels/bluesky/`;

  test('every element id the shell, queue view and figure renderer look up exists in index.html', () => {
    // The bundle has no build step and is served as authored, so a renamed id
    // fails only at runtime, in the operator's browser, as a silently dead
    // control. This is the drift-net for that. (plans-view.js gets the same
    // guard in draft-client.test.mjs.)
    //
    // figure-renderer.js contributes nothing today — it is handed its
    // containers and looks nothing up — and is scanned precisely so that stays
    // true: the first `byId` added there has to name a real element.
    const source = [`${BUNDLE}panel.js`, `${BUNDLE}queue-view.js`, `${BUNDLE}figure-renderer.js`]
      .map((path) => readFileSync(path, 'utf-8'))
      .join('\n');
    const html = readFileSync(`${BUNDLE}index.html`, 'utf-8');

    const referenced = [...source.matchAll(/(?:byId|getElementById)\(\s*'([^']+)'/g)].map(
      (match) => match[1]
    );
    const declared = new Set([...html.matchAll(/\bid="([^"]+)"/g)].map((match) => match[1]));

    expect(referenced.length).toBeGreaterThan(10);
    expect(referenced.filter((id) => !declared.has(id))).toEqual([]);
  });

  test('the manifest names the panel id the registry registers', () => {
    const manifest = JSON.parse(readFileSync(`${BUNDLE}manifest.json`, 'utf-8'));
    expect(manifest.id).toBe('bluesky');
    expect(manifest.label).toBe('Bluesky');
    expect(manifest.entry).toBe('index.html');
  });

  test('the toolbar is the page’s top row: no header of its own, no tab strip', () => {
    // One header row (DESIGN.md §12): no in-body header, no tab strip.
    const html = readFileSync(`${BUNDLE}index.html`, 'utf-8');
    expect(html).toContain('<title>Bluesky</title>');
    for (const retired of ['<h1>', 'panel-chrome', 'panel-tabs', 'status-strip', 'role="tab"']) {
      expect(html.slice(html.indexOf('<body>'), html.indexOf('id="view-plans"'))).not.toContain(
        retired
      );
    }
    const root = html.indexOf('id="panel-root"');
    const toolbar = html.indexOf('class="osprey-panel-toolbar"');
    expect(toolbar).toBeGreaterThan(root);
    // Nothing but a comment sits between the root and its toolbar.
    expect(
      html
        .slice(html.indexOf('>', root) + 1, toolbar)
        .replace(/<!--[\s\S]*?-->/g, '')
        .trim()
    ).toBe('<div');
  });

  test('the queue controls render OUTSIDE the three view containers, in the toolbar', () => {
    // The whole point of the toolbar's end: a halt must never be a view switch
    // away while a plan is moving. If either halt ever migrates inside a view
    // container, it becomes invisible on the other two views. Start lives in
    // the same toolbar — the Queue view is where it is SHOWN (stripControls),
    // but there is exactly one set of controls, not one per view.
    const html = readFileSync(`${BUNDLE}index.html`, 'utf-8');
    const toolbar = html.indexOf('class="osprey-panel-toolbar"');
    const firstView = html.indexOf('id="view-plans"');
    expect(firstView).toBeGreaterThan(-1);
    for (const id of [
      'plan-sidebar-toggle',
      'view-switch',
      'lane-select',
      'queue-state-chip',
      'start-btn',
      'stop-btn',
      'abort-btn',
    ]) {
      const at = html.indexOf(`id="${id}"`);
      expect(at, `${id} must sit in the toolbar`).toBeGreaterThan(toolbar);
      expect(at, `${id} must precede the view containers`).toBeLessThan(firstView);
    }
    expect(html.indexOf('id="queue-banner"')).toBeLessThan(firstView);
    // Start is the one primary button; the halts are plain buttons.
    expect(html).toMatch(/<button[^>]*id="start-btn"[^>]*class="osprey-btn primary"/);
    expect(html).toMatch(/<button[^>]*id="stop-btn"[^>]*class="osprey-btn"/);
    expect(html).toMatch(/<button[^>]*id="abort-btn"[^>]*class="osprey-btn"/);
    // The folded "Queue controls ▸" disclosure is gone for good: the halts
    // hide and show by state, never behind a click.
    expect(html).not.toContain('halts-toggle');
    expect(html).not.toContain('Queue controls');
  });

  test('the figure renders ABOVE the data table, and the table ships collapsed', () => {
    // Source order is the whole fix. A run's figure is the plan's own answer
    // to what the run means; the table is the raw material behind it. With the
    // table first, every run opened onto a wall of numbers and the operator
    // had to scroll to see the result they asked for.
    const html = readFileSync(`${BUNDLE}index.html`, 'utf-8');
    const figure = html.indexOf('id="figure-card"');
    const table = html.indexOf('id="data-card"');
    expect(figure).toBeGreaterThan(-1);
    expect(table).toBeGreaterThan(figure);

    // `<details>` with no `open` attribute. A default-open disclosure would
    // restore exactly the behaviour this replaces.
    const details = html.slice(html.indexOf('id="table-details"'));
    expect(details.slice(0, details.indexOf('>'))).not.toContain('open');
  });

  test('the abort button never ships disabled either', () => {
    // Same pin as the halt below, on the control that matters most: this is
    // the only surface that stops a plan already moving hardware. panel.js
    // sets NO `disabled` property on #abort-btn, so an attribute here would be
    // permanent — `className` assignment replaces classes, not attributes.
    const html = readFileSync(`${BUNDLE}index.html`, 'utf-8');
    const abortButton = html.match(/<button[^>]*id="abort-btn"[^>]*>/);
    expect(abortButton).not.toBeNull();
    if (!abortButton) throw new Error('unreachable: #abort-btn asserted present');
    expect(abortButton[0]).not.toMatch(/\bdisabled\b/);
    // Resting class only: `confirm` is the armed second step's, and shipping
    // it as the default paints a halt as the consequential action.
    expect(abortButton[0]).not.toMatch(/\bconfirm\b/);
  });

  test('the halt button never ships disabled', () => {
    // Direct pin on the invariant. panel.js sets NO `disabled` property on
    // #stop-btn — by design, since the halt has no disabled state — so an
    // attribute here is not a default, it is permanent: it would survive every
    // render and leave the operator with a dead halt in every queue state.
    // `className` assignment replaces classes, not attributes, so nothing in
    // the render path can undo it.
    const html = readFileSync(`${BUNDLE}index.html`, 'utf-8');
    const stopButton = html.match(/<button[^>]*id="stop-btn"[^>]*>/);
    expect(stopButton).not.toBeNull();
    if (!stopButton) throw new Error('unreachable: #stop-btn asserted present');
    expect(stopButton[0]).not.toMatch(/\bdisabled\b/);
    // Resting class only — `confirm` is the armed withdrawal's, added by
    // stopButtonClass, and shipping it as the default paints the safe halt as
    // the consequential action before any render runs.
    expect(stopButton[0]).not.toMatch(/\bconfirm\b/);
  });

  test('the pre-script empty states claim nothing either', () => {
    // The static markup is what an operator sees for the instant before
    // panel.js runs (and for good, if the module fails to load). It must not
    // assert an empty queue any more than the rendered state does.
    const html = readFileSync(`${BUNDLE}index.html`, 'utf-8');
    expect(html).not.toContain('>Nothing queued.<');
    expect(html).not.toContain('>No completed runs yet.<');
    expect(html).toContain('Queue contents unknown');
  });
});

// ---------------------------------------------------------------------------
// Booting the real bundle
// ---------------------------------------------------------------------------

/**
 * The layer the pure tests cannot see: the actual index.html markup driven by
 * the actual panel.js, wired together.
 *
 * Two findings in a row lived exactly here — a control that ships `disabled`
 * with no code path to clear it, and empty states asserting contents the panel
 * never read. Both are invisible to a module-level test (every pure helper
 * returns the right answer; nothing applies it to the shipped button) and
 * invisible to the id drift-net (the id exists, it is just dead). Booting the
 * bundle is what closes that gap.
 */
describe('booting the shipped bundle', () => {
  const BUNDLE = `${cwd()}/src/osprey/interfaces/bluesky_web/panels/bluesky/`;

  /** Captures the panel's EventSource so a test can push frames at it. */
  const BootEventSource = fakeEventSourceClass();

  /** @returns {{stopBtn: any, startBtn: any, abortBtn: any, pushFrame: (f: any) => void}} */
  function boot() {
    // Body only: the <head> carries module scripts for the design-system
    // assets, which have no server here. The body is the markup under test.
    const html = readFileSync(`${BUNDLE}index.html`, 'utf-8');
    const body = html.match(/<body>([\s\S]*)<\/body>/);
    if (!body) throw new Error('could not extract <body> from index.html');
    document.body.innerHTML = body[1].replace(/<script[\s\S]*?<\/script>/g, '');

    const byId = (/** @type {string} */ id) => /** @type {any} */ (document.getElementById(id));
    return {
      stopBtn: byId('stop-btn'),
      startBtn: byId('start-btn'),
      abortBtn: byId('abort-btn'),
      pushFrame(frameObject) {
        // Only the QUEUE stream: the merged bundle also opens the shared
        // plan-draft stream, and a queue frame pushed at that one would be
        // read as a draft frame with a revision gap.
        for (const source of BootEventSource.opened) {
          if (source.url.includes('/queue/events') && source.onmessage) {
            source.onmessage({ data: JSON.stringify(frameObject) });
          }
        }
      },
    };
  }

  /**
   * Pick one of the panel's ⋯ entries exactly as the hub's round-trip
   * delivers it (`canopy-host-header-action` with the menu id and the entry).
   *
   * @param {string} entry
   */
  function pickMenuEntry(entry) {
    window.dispatchEvent(
      new MessageEvent('message', {
        data: { type: 'canopy-host-header-action', id: MENU_ID, value: entry },
        origin: window.location.origin,
      })
    );
  }

  beforeEach(() => {
    BootEventSource.opened = [];
    vi.resetModules();
    vi.stubGlobal('EventSource', BootEventSource);
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => ({ ok: true, status: 200, json: async () => [] }))
    );
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    document.body.innerHTML = '';
  });

  test('the plan sidebar width is read under the storage scope, from the old key', async () => {
    // The shared panel sidebar keeps the key the old splitter stored under, so
    // a width an operator chose before the redesign carries over.
    document.documentElement.setAttribute('data-osprey-storage-scope', 'bob');
    localStorage.setItem('osprey-plan-sidebar-width', '420');
    localStorage.setItem('osprey-plan-sidebar-width--bob', '300');
    try {
      boot();
      await import(`${BUNDLE}panel.js`);
      const sidebar = /** @type {HTMLElement} */ (document.getElementById('plan-sidebar'));
      expect(sidebar.style.width).toBe('300px');
      expect(sidebar.dataset.open).toBe('true');
    } finally {
      document.documentElement.removeAttribute('data-osprey-storage-scope');
      localStorage.clear();
    }
  });

  test('the halt is live from first paint, before any frame arrives', async () => {
    const panel = boot();
    // Pre-import: the shipped markup itself must not disable it.
    expect(panel.stopBtn.disabled).toBe(false);
    await import(`${BUNDLE}panel.js`);
    // Post-boot, still before any queue frame — this is exactly the window in
    // which a queue may already be executing.
    expect(panel.stopBtn.disabled).toBe(false);
  });

  test('the halt stays live across every queue state', async () => {
    const panel = boot();
    await import(`${BUNDLE}panel.js`);

    const states = [
      { manager_state: 'idle', queue_stop_pending: false },
      { manager_state: 'executing_queue', queue_stop_pending: false },
      { manager_state: 'executing_queue', queue_stop_pending: true },
      { manager_state: 'paused', queue_stop_pending: false },
    ];
    for (const overrides of states) {
      panel.pushFrame({
        type: 'queue',
        status: summary(overrides),
        items: [item()],
        running_item: null,
      });
      expect(panel.stopBtn.disabled, `stop disabled while ${overrides.manager_state}`).toBe(false);
    }
  });

  test('start IS managed across the same frames — proving renders landed', async () => {
    // The control: without this, "stop is never disabled" could just mean the
    // render never ran. Start must actually flip as the queue changes.
    const panel = boot();
    await import(`${BUNDLE}panel.js`);

    panel.pushFrame({ type: 'queue', status: summary(), items: [], running_item: null });
    expect(panel.startBtn.disabled).toBe(false); // stopped: can be started
    expect(panel.startBtn.textContent).toBe(START_LABEL);

    panel.pushFrame({
      type: 'queue',
      status: summary({ queue_autostart_enabled: true }),
      items: [],
      running_item: null,
    });
    expect(panel.startBtn.disabled).toBe(true); // already started

    panel.pushFrame({
      type: 'queue',
      status: summary({ manager_state: 'executing_queue' }),
      items: [item()],
      running_item: null,
    });
    expect(panel.startBtn.disabled).toBe(true); // already draining
  });

  test('the halts go quiet while nothing moves, and stay live', async () => {
    const panel = boot();
    await import(`${BUNDLE}panel.js`);

    panel.pushFrame({ type: 'queue', status: summary(), items: [], running_item: null });
    expect(panel.stopBtn.className).toContain('halt-idle');
    expect(panel.abortBtn.className).toContain('halt-idle');
    expect(panel.stopBtn.disabled).toBe(false);
    expect(panel.abortBtn.disabled).toBe(false);

    panel.pushFrame({
      type: 'queue',
      status: summary({ manager_state: 'executing_queue', running_item_uid: 'uid-r' }),
      items: [],
      running_item: item({ item_uid: 'uid-r' }),
    });
    expect(panel.stopBtn.className).not.toContain('halt-idle');
    expect(panel.abortBtn.className).not.toContain('halt-idle');
    // Armed for the second click: the caution colour wins over quiet.
    panel.pushFrame({ type: 'queue', status: summary(), items: [], running_item: null });
    panel.abortBtn.click();
    expect(panel.abortBtn.className).toContain('confirm');
    expect(panel.abortBtn.className).not.toContain('halt-idle');
  });

  test('the ⋯ Clear arms a note on the Queued card; its Confirm sends DELETE /queue/items', async () => {
    const panel = boot();
    await import(`${BUNDLE}panel.js`);
    const fetchMock = /** @type {any} */ (globalThis.fetch);
    const note = /** @type {any} */ (document.getElementById('clear-note'));

    // Nothing waiting: a (stale) pick arms nothing.
    panel.pushFrame({ type: 'queue', status: summary(), items: [], running_item: null });
    pickMenuEntry(MENU_ENTRY.clearQueue);
    expect(note.hidden).toBe(true);

    panel.pushFrame({
      type: 'queue',
      status: summary({ items_in_queue: 2 }),
      items: [item(), item({ item_uid: 'uid-2' })],
      running_item: null,
    });
    const before = fetchMock.mock.calls.length;
    pickMenuEntry(MENU_ENTRY.clearQueue);
    expect(fetchMock.mock.calls.length).toBe(before); // armed only
    // The Queue view opens on it, with the note at the top of the Queued card.
    expect(/** @type {any} */ (document.getElementById('view-queue')).hidden).toBe(false);
    expect(note.hidden).toBe(false);
    expect(note.closest('#queue-card')).not.toBeNull();
    expect(note.textContent).toContain('all 2 waiting plans');
    const [confirm, cancel] = note.querySelectorAll('button');
    expect(confirm.textContent).toBe(CONFIRM_CLEAR_LABEL);
    expect(cancel.textContent).toBe(CANCEL_CLEAR_LABEL);

    confirm.click();
    expect(fetchMock.mock.calls.length).toBe(before + 1);
    const [url, init] = fetchMock.mock.calls[before];
    expect(String(url)).toContain('/queue/items');
    expect(String(url)).not.toContain('/queue/items/');
    expect(init.method).toBe('DELETE');
    expect(note.hidden).toBe(true);

    // Cancel disarms and sends nothing.
    pickMenuEntry(MENU_ENTRY.clearQueue);
    note.querySelectorAll('button')[1].click();
    expect(note.hidden).toBe(true);
    expect(fetchMock.mock.calls.length).toBe(before + 1);
    // A frame with nothing waiting disarms a half-armed confirm.
    pickMenuEntry(MENU_ENTRY.clearQueue);
    expect(note.hidden).toBe(false);
    panel.pushFrame({ type: 'queue', status: summary(), items: [], running_item: null });
    expect(note.hidden).toBe(true);
  });

  test('a success banner is a receipt: it leaves by itself, a refusal stays', async () => {
    vi.useFakeTimers();
    try {
      const panel = boot();
      await import(`${BUNDLE}panel.js`);
      const banner = /** @type {any} */ (document.getElementById('queue-banner'));

      panel.pushFrame({ type: 'queue', status: summary(), items: [], running_item: null });
      panel.startBtn.click();
      await vi.advanceTimersByTimeAsync(0);
      expect(banner.hidden).toBe(false);
      expect(banner.textContent).toContain('Queue started');
      await vi.advanceTimersByTimeAsync(6000);
      expect(banner.hidden).toBe(true);

      vi.stubGlobal(
        'fetch',
        vi.fn(async () => ({
          ok: false,
          status: 403,
          json: async () => ({
            detail: { code: 'launch_token_invalid', detail: 'no token', manager_state: 'idle' },
          }),
        }))
      );
      panel.startBtn.click();
      await vi.advanceTimersByTimeAsync(0);
      expect(banner.hidden).toBe(false);
      await vi.advanceTimersByTimeAsync(60000);
      expect(banner.hidden).toBe(false); // a refusal is a state, not a receipt
    } finally {
      vi.useRealTimers();
    }
  });

  test('the queue chip says the state and opens one sentence per control', async () => {
    const panel = boot();
    await import(`${BUNDLE}panel.js`);
    const chip = /** @type {any} */ (document.getElementById('queue-state-chip'));
    // First paint: connecting, as a button that opens its detail.
    expect(chip.tagName).toBe('BUTTON');
    expect(chip.className).toBe('osprey-chip osprey-chip--connecting');
    expect(chip.textContent).toBe('connecting…');

    panel.pushFrame({
      type: 'queue',
      status: summary({ manager_state: 'executing_queue' }),
      items: [],
      running_item: null,
    });
    expect(chip.className).toBe('osprey-chip osprey-chip--info');
    expect(chip.textContent).toBe('running');
    expect(chip.getAttribute('aria-label')).toBe('Queue status: running');
    panel.pushFrame({ type: 'queue', status: summary(), items: [], running_item: null });
    expect(chip.className).toBe('osprey-chip');

    chip.click();
    const popover = /** @type {any} */ (document.getElementById('osprey-info-popover'));
    expect(popover.hidden).toBe(false);
    for (const sentence of [CONTROL_HINTS.start, CONTROL_HINTS.stop, CONTROL_HINTS.abort]) {
      expect(popover.textContent).toContain(sentence);
    }
    expect(popover.textContent).toContain('manager: idle');
    // The retired "?" tip beside the buttons is gone for good.
    expect(document.querySelector('.osprey-info, .osprey-tip')).toBeNull();
  });

  /**
   * A fetch stub for the history tests: `GET /runs` serves two finished runs,
   * every other call (the writes, the streams' first reads) answers 200.
   * @param {Array<Record<string, unknown>>} [runs]
   */
  function stubHistoryFetch(runs = HISTORY_RUNS) {
    return vi.fn(async (/** @type {any} */ url, /** @type {any} */ init) => {
      const method = init?.method || 'GET';
      if (method === 'GET' && String(url).endsWith('/runs')) {
        return { ok: true, status: 200, json: async () => runs };
      }
      return { ok: true, status: 200, json: async () => ({}) };
    });
  }
  const HISTORY_RUNS = [
    { id: 'r2', status: 'error', plan_name: 'orm', error: 'boom' },
    { id: 'r1', status: 'completed', plan_name: 'orm' },
  ];

  test('each finished run has a remove control: one click drops it and re-reads the list', async () => {
    const fetchMock = stubHistoryFetch();
    vi.stubGlobal('fetch', fetchMock);
    boot();
    await import(`${BUNDLE}panel.js`);
    const list = /** @type {any} */ (document.getElementById('history-items'));
    await vi.waitFor(() => expect(list.querySelectorAll('.queue-row')).toHaveLength(2));

    const removes = list.querySelectorAll('button[data-action="remove-run"]');
    expect(removes).toHaveLength(2);
    expect(removes[0].dataset.uid).toBe('r2');
    expect(removes[0].getAttribute('aria-label')).toContain('Removes this run');

    const before = fetchMock.mock.calls.length;
    removes[0].click();
    await vi.waitFor(() => expect(fetchMock.mock.calls.length).toBeGreaterThanOrEqual(before + 3));
    const [url, init] = fetchMock.mock.calls[before];
    expect(String(url)).toContain('/runs/r2');
    expect(init.method).toBe('DELETE');
    // The list is re-read right away, not left to the next frame — and the
    // withdrawals listed under it are re-read in the same pass.
    const followUps = fetchMock.mock.calls.slice(before + 1);
    const reread = followUps.find(([again]) => /\/runs$/.test(String(again)));
    expect(reread).toBeDefined();
    expect(reread?.[1]?.method ?? 'GET').toBe('GET');
    expect(followUps.some(([again]) => String(again).endsWith('/queue/removals'))).toBe(true);
  });

  test('a withdrawal is listed under the runs: no badge, no actions, nothing to open', async () => {
    const fetchMock = vi.fn(async (/** @type {any} */ url, /** @type {any} */ init) => {
      const method = init?.method || 'GET';
      if (method === 'GET' && String(url).endsWith('/runs')) {
        return { ok: true, status: 200, json: async () => HISTORY_RUNS };
      }
      if (method === 'GET' && String(url).endsWith('/queue/removals')) {
        return {
          ok: true,
          status: 200,
          json: async () => [
            {
              at: '2026-09-19T21:05:00+00:00',
              action: 'remove',
              owner: 'anna',
              name: 'count_scan',
            },
          ],
        };
      }
      return { ok: true, status: 200, json: async () => ({}) };
    });
    vi.stubGlobal('fetch', fetchMock);
    stampFacilityZone(FACILITY_ZONE);
    // Only Date is faked, so vi.waitFor's timers stay real.
    vi.useFakeTimers({ toFake: ['Date'] });
    vi.setSystemTime(new Date('2026-09-19T21:30:00Z'));
    try {
      boot();
      await import(`${BUNDLE}panel.js`);
      const list = /** @type {any} */ (document.getElementById('history-items'));
      await vi.waitFor(() => expect(list.querySelectorAll('.queue-row.removal')).toHaveLength(1));

      const row = list.querySelector('.queue-row.removal');
      expect(row.querySelector('.queue-time').textContent).toBe(
        at(FACILITY_ZONE, CLOCK, '2026-09-19T21:05:00Z')
      );
      expect(row.querySelector('.queue-name').textContent).toBe('anna removed count_scan');
      // Not a run: nothing to select, nothing to open, no control on it.
      expect(row.querySelector('button')).toBeNull();
      expect(row.querySelector('.badge')).toBeNull();
      expect(row.querySelector('[data-run-id]')).toBeNull();
      // And it sits under the completed runs, not among them.
      const rows = [...list.querySelectorAll('.queue-row')];
      expect(rows[rows.length - 1]).toBe(row);
    } finally {
      vi.useRealTimers();
      stampFacilityZone(null);
    }
  });

  test('the history Clear arms only once runs are listed; its Confirm sends DELETE /history', async () => {
    /** @type {(value: any) => void} */
    let answerRuns = () => {};
    const fetchMock = vi.fn((/** @type {any} */ url, /** @type {any} */ init) => {
      const method = init?.method || 'GET';
      if (method === 'GET' && String(url).endsWith('/runs')) {
        return new Promise((resolve) => {
          answerRuns = resolve;
        });
      }
      return Promise.resolve({ ok: true, status: 200, json: async () => ({}) });
    });
    vi.stubGlobal('fetch', fetchMock);
    boot();
    const note = /** @type {any} */ (document.getElementById('history-clear-note'));
    await import(`${BUNDLE}panel.js`);
    // Before the read lands there is nothing to clear: a pick arms nothing.
    pickMenuEntry(MENU_ENTRY.clearHistory);
    expect(note.hidden).toBe(true);
    answerRuns({ ok: true, status: 200, json: async () => HISTORY_RUNS });
    const list = /** @type {any} */ (document.getElementById('history-items'));
    await vi.waitFor(() => expect(list.querySelectorAll('.queue-row')).toHaveLength(2));

    const before = fetchMock.mock.calls.length;
    pickMenuEntry(MENU_ENTRY.clearHistory);
    expect(fetchMock.mock.calls.length).toBe(before); // armed only
    expect(note.hidden).toBe(false);
    expect(note.closest('#history-card')).not.toBeNull();
    expect(note.textContent).toContain('all 2 completed runs');

    note.querySelector('button').click();
    expect(note.hidden).toBe(true);
    await vi.waitFor(() => expect(fetchMock.mock.calls.length).toBeGreaterThanOrEqual(before + 1));
    const [url, init] = fetchMock.mock.calls[before];
    expect(String(url)).toMatch(/\/history$/);
    expect(init.method).toBe('DELETE');
  });

  test('withdrawals alone keep the history Clear live, and the note says what goes', async () => {
    const fetchMock = vi.fn(async (/** @type {any} */ url, /** @type {any} */ init) => {
      const method = init?.method || 'GET';
      if (method === 'GET' && String(url).endsWith('/runs')) {
        return { ok: true, status: 200, json: async () => [] };
      }
      if (method === 'GET' && String(url).endsWith('/queue/removals')) {
        return {
          ok: true,
          status: 200,
          json: async () => [
            { at: '2026-09-19T21:05:00+00:00', action: 'remove', owner: 'anna', name: 'orm' },
            { at: '2026-09-19T21:00:00+00:00', action: 'abort', owner: 'bob', name: 'orm' },
          ],
        };
      }
      return { ok: true, status: 200, json: async () => ({}) };
    });
    vi.stubGlobal('fetch', fetchMock);
    boot();
    await import(`${BUNDLE}panel.js`);
    const list = /** @type {any} */ (document.getElementById('history-items'));
    const note = /** @type {any} */ (document.getElementById('history-clear-note'));

    // No completed runs at all, and the Clear is still the way these rows go.
    await vi.waitFor(() => expect(list.querySelectorAll('.queue-row.removal')).toHaveLength(2));
    pickMenuEntry(MENU_ENTRY.clearHistory);
    expect(note.querySelector('.confirm-note-text').textContent).toBe(
      'Remove the 2 removed-plan rows from the list?'
    );

    const before = fetchMock.mock.calls.length;
    note.querySelector('button').click();
    await vi.waitFor(() => expect(fetchMock.mock.calls.length).toBeGreaterThanOrEqual(before + 1));
    const [url, init] = fetchMock.mock.calls[before];
    expect(String(url)).toMatch(/\/history$/);
    expect(init.method).toBe('DELETE');
  });

  test('withdrawals alone hide the history empty line', async () => {
    const fetchMock = vi.fn(async (/** @type {any} */ url, /** @type {any} */ init) => {
      const method = init?.method || 'GET';
      if (method === 'GET' && String(url).endsWith('/runs')) {
        return { ok: true, status: 200, json: async () => [] };
      }
      if (method === 'GET' && String(url).endsWith('/queue/removals')) {
        return {
          ok: true,
          status: 200,
          json: async () => [
            { at: '2026-09-19T21:05:00+00:00', action: 'remove', owner: 'anna', name: 'orm' },
          ],
        };
      }
      return { ok: true, status: 200, json: async () => ({}) };
    });
    vi.stubGlobal('fetch', fetchMock);
    boot();
    await import(`${BUNDLE}panel.js`);
    const items = /** @type {any} */ (document.getElementById('history-items'));

    await vi.waitFor(() => expect(items.querySelectorAll('.queue-row.removal').length).toBe(1));
    expect(/** @type {any} */ (document.getElementById('history-empty')).hidden).toBe(true);
  });

  test('a truly empty history says so', async () => {
    boot();
    await import(`${BUNDLE}panel.js`);
    const empty = /** @type {any} */ (document.getElementById('history-empty'));

    await vi.waitFor(() => expect(empty.textContent).toBe('No completed runs yet.'));
    expect(empty.hidden).toBe(false);
  });

  test('the withdrawal takes two clicks and the plain stop takes one', async () => {
    const panel = boot();
    await import(`${BUNDLE}panel.js`);
    const fetchMock = /** @type {any} */ (globalThis.fetch);

    panel.pushFrame({
      type: 'queue',
      status: summary({ manager_state: 'executing_queue' }),
      items: [],
      running_item: null,
    });
    const before = fetchMock.mock.calls.length;
    panel.stopBtn.click();
    expect(fetchMock.mock.calls.length).toBe(before + 1);
    expect(fetchMock.mock.calls[before][1].body).toContain('"cancel":false');

    panel.pushFrame({
      type: 'queue',
      status: summary({ manager_state: 'executing_queue', queue_stop_pending: true }),
      items: [],
      running_item: null,
    });
    expect(panel.stopBtn.textContent).toContain('Withdraw');
    const armed = fetchMock.mock.calls.length;
    panel.stopBtn.click();
    // First click only arms — no request yet.
    expect(fetchMock.mock.calls.length).toBe(armed);
    expect(panel.stopBtn.className).toContain('confirm');
    panel.stopBtn.click();
    expect(fetchMock.mock.calls.length).toBe(armed + 1);
    expect(fetchMock.mock.calls[armed][1].body).toContain('"cancel":true');
  });

  test('the abort is live from first paint, before any frame arrives', async () => {
    const panel = boot();
    expect(panel.abortBtn.disabled).toBe(false);
    await import(`${BUNDLE}panel.js`);
    // The window before the first frame is exactly when a plan may already be
    // moving hardware and nobody here knows it yet.
    expect(panel.abortBtn.disabled).toBe(false);
  });

  test('the abort stays live across every queue state', async () => {
    const panel = boot();
    await import(`${BUNDLE}panel.js`);

    /** @type {Array<{label: string, status: any, running: any}>} */
    const frames = [
      { label: 'idle', status: summary(), running: null },
      {
        label: 'executing',
        status: summary({ manager_state: 'executing_queue' }),
        running: item(),
      },
      { label: 'paused', status: summary({ manager_state: 'paused' }), running: item() },
      {
        label: 'stop-pending',
        status: summary({ manager_state: 'executing_queue', queue_stop_pending: true }),
        running: item(),
      },
      // The manager could not be read at all — the state a panel is most
      // tempted to grey a control out in, and the one where it must not.
      {
        label: 'unavailable',
        status: { available: false, reason: 'manager_unreachable' },
        running: null,
      },
    ];
    for (const { label, status, running } of frames) {
      panel.pushFrame({ type: 'queue', status, items: [], running_item: running });
      expect(panel.abortBtn.disabled, `abort disabled while ${label}`).toBe(false);
    }
  });

  test('the abort takes two clicks and drives the real wire call', async () => {
    const panel = boot();
    await import(`${BUNDLE}panel.js`);
    const fetchMock = /** @type {any} */ (globalThis.fetch);

    panel.pushFrame({
      type: 'queue',
      status: summary({ manager_state: 'executing_queue' }),
      items: [],
      running_item: item(),
    });

    const before = fetchMock.mock.calls.length;
    panel.abortBtn.click();
    // First click only arms: no request, and the caution treatment appears.
    expect(fetchMock.mock.calls.length).toBe(before);
    expect(panel.abortBtn.className).toContain('confirm');
    expect(panel.abortBtn.textContent).toContain('Confirm');

    panel.abortBtn.click();
    expect(fetchMock.mock.calls.length).toBe(before + 1);
    const [url, init] = fetchMock.mock.calls[before];
    expect(String(url)).toContain('/queue/abort');
    expect(init.method).toBe('POST');
    // And it disarms, so a third stray click cannot fire a second abort.
    expect(panel.abortBtn.className).not.toContain('confirm');
  });

  test('a failed halt paints the banner RED, not the by-design amber', async () => {
    // The end of the wire, in the DOM: an `abort_pause_timeout` means the plan
    // may still be moving hardware, and it must not look like an unarmed
    // start. Driven through the real click path so a regression anywhere
    // between the button and `setBanner` is caught.
    const refusal = {
      detail: {
        code: 'abort_pause_timeout',
        detail: 'NOTHING WAS ABORTED and the plan may still be running.',
      },
    };
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url) =>
        String(url).includes('/queue/abort')
          ? { ok: false, status: 503, json: async () => refusal }
          : { ok: true, status: 200, json: async () => [] }
      )
    );

    const panel = boot();
    await import(`${BUNDLE}panel.js`);
    const banner = /** @type {any} */ (document.getElementById('queue-banner'));

    panel.pushFrame({
      type: 'queue',
      status: summary({ manager_state: 'executing_queue' }),
      items: [],
      running_item: item(),
    });
    panel.abortBtn.click();
    panel.abortBtn.click();

    await vi.waitFor(() => expect(banner.hidden).toBe(false));
    expect(banner.className).toContain('banner-err');
    expect(banner.className).not.toContain('banner-warn');
    expect(banner.textContent).toContain('NOTHING WAS ABORTED');
  });

  test('a by-design refusal on an ORDINARY write still reads as a warning', async () => {
    // Negative control for the test above: if every refusal painted red, the
    // red on a failed halt would carry no information at all.
    const refusal = {
      detail: {
        code: 'launch_token_required',
        detail: 'Starting the queue requires an arming token; none is configured.',
      },
    };
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url) =>
        String(url).includes('/queue/start')
          ? { ok: false, status: 503, json: async () => refusal }
          : { ok: true, status: 200, json: async () => [] }
      )
    );

    const panel = boot();
    await import(`${BUNDLE}panel.js`);
    const banner = /** @type {any} */ (document.getElementById('queue-banner'));

    panel.pushFrame({ type: 'queue', status: summary(), items: [item()], running_item: null });
    panel.startBtn.click();

    await vi.waitFor(() => expect(banner.hidden).toBe(false));
    expect(banner.className).toContain('banner-warn');
    expect(banner.className).not.toContain('banner-err');
  });

  /**
   * The parsed body of the last `POST /queue/start` the panel issued.
   *
   * @param {any} fetchMock
   * @returns {any}
   */
  function lastStartBody(fetchMock) {
    const call = [...fetchMock.mock.calls]
      .reverse()
      .find((/** @type {any[]} */ entry) => String(entry[0]).includes('/queue/start'));
    if (!call) throw new Error('the panel issued no POST /queue/start');
    return JSON.parse(String(call[1].body));
  }

  test('Start binds the start to the queue the operator is looking at', async () => {
    // The uid in the body is what lets the bridge tell "start this queue" from
    // "start whatever is there now": it compares the uid under its arming lock
    // and refuses when the list moved between the glance and the click. An
    // empty body asks for the second meaning, so a start approved against one
    // queue could arm another — which is the whole failure this row pins shut.
    const panel = boot();
    await import(`${BUNDLE}panel.js`);
    const fetchMock = /** @type {any} */ (globalThis.fetch);

    panel.pushFrame({
      type: 'queue',
      status: summary({ plan_queue_uid: 'q7' }),
      items: [item()],
      running_item: null,
    });
    panel.startBtn.click();

    await vi.waitFor(() =>
      expect(lastStartBody(fetchMock)).toEqual({ expected_plan_queue_uid: 'q7' })
    );
  });

  test('a later frame moves what the next Start click binds to', async () => {
    // The uid is read at the CLICK, not captured when a frame arrives. That is
    // what makes the answer to a refused start "look, then click again": the
    // stream is the panel's only reader of the queue, so a queue that moved has
    // already delivered the frame carrying its new uid, and the next click
    // binds to the list on screen rather than re-sending a uid the bridge has
    // already rejected.
    const panel = boot();
    await import(`${BUNDLE}panel.js`);
    const fetchMock = /** @type {any} */ (globalThis.fetch);

    panel.pushFrame({
      type: 'queue',
      status: summary({ plan_queue_uid: 'q7' }),
      items: [item()],
      running_item: null,
    });
    panel.pushFrame({
      type: 'queue',
      status: summary({ plan_queue_uid: 'q8' }),
      items: [item()],
      running_item: null,
    });
    panel.startBtn.click();

    await vi.waitFor(() =>
      expect(lastStartBody(fetchMock)).toEqual({ expected_plan_queue_uid: 'q8' })
    );
  });

  /** The frame the bridge sends when it could not read the list. */
  const UNKNOWN_FRAME = {
    type: 'queue',
    status: {
      available: false,
      reason: 'manager_unreachable',
      retryable: true,
      detail: "Queue server did not answer 'queue_get'",
      manager_state: null,
      plan_queue_uid: null,
      queue_stop_pending: null,
    },
    items: [],
    running_item: null,
  };

  test('an unread queue reads as unknown: Start is off, Stop and Abort are sent', async () => {
    const panel = boot();
    await import(`${BUNDLE}panel.js`);
    const fetchMock = /** @type {any} */ (globalThis.fetch);
    const list = /** @type {any} */ (document.getElementById('queue-empty'));

    panel.pushFrame(UNKNOWN_FRAME);

    expect(list.hidden).toBe(false);
    expect(list.querySelector('.osprey-state')).not.toBeNull();
    expect(list.textContent).toContain('Queue contents unknown');
    expect(list.textContent).not.toContain('Nothing queued');

    expect(panel.startBtn.disabled).toBe(true);
    expect(panel.startBtn.title).toBe('The queue manager could not be read.');
    panel.startBtn.click();
    expect(startCalls(fetchMock)).toHaveLength(0);

    const sent = (/** @type {string} */ path) =>
      fetchMock.mock.calls.filter((/** @type {any[]} */ entry) => String(entry[0]).includes(path));
    expect(panel.stopBtn.disabled).toBe(false);
    panel.stopBtn.click();
    expect(sent('/queue/stop')).toHaveLength(1);
    expect(panel.abortBtn.disabled).toBe(false);
    panel.abortBtn.click();
    panel.abortBtn.click();
    expect(sent('/queue/abort')).toHaveLength(1);

    // The list arrives: a queue that is really empty says so, and can be armed.
    panel.pushFrame({
      type: 'queue',
      status: summary({ plan_queue_uid: 'q7' }),
      items: [],
      running_item: null,
    });
    expect(list.textContent).toBe('Nothing queued.');
    expect(panel.startBtn.disabled).toBe(false);
    panel.startBtn.click();
    expect(lastStartBody(fetchMock)).toEqual({ expected_plan_queue_uid: 'q7' });
  });

  test('a frame without a queue uid sends no start', async () => {
    const panel = boot();
    await import(`${BUNDLE}panel.js`);
    const fetchMock = /** @type {any} */ (globalThis.fetch);

    panel.pushFrame({
      type: 'queue',
      status: summary({ plan_queue_uid: null }),
      items: [item()],
      running_item: null,
    });
    expect(panel.startBtn.disabled).toBe(true);
    panel.startBtn.click();

    expect(startCalls(fetchMock)).toHaveLength(0);
  });

  test('an unread queue between the two clicks of an abort does not cost a third', async () => {
    // The frame says nothing about the running plan, so it is no evidence that
    // the plan the operator is stopping has ended.
    const panel = boot();
    await import(`${BUNDLE}panel.js`);
    const fetchMock = /** @type {any} */ (globalThis.fetch);

    panel.pushFrame({
      type: 'queue',
      status: summary({ manager_state: 'executing_queue' }),
      items: [],
      running_item: item(),
    });
    panel.abortBtn.click();
    panel.pushFrame(UNKNOWN_FRAME);
    panel.abortBtn.click();

    expect(
      fetchMock.mock.calls.some((/** @type {any[]} */ entry) =>
        String(entry[0]).includes('/queue/abort')
      )
    ).toBe(true);
  });

  test('a run is followed when it finishes, not when the queue goes unread', async () => {
    const panel = boot();
    await import(`${BUNDLE}panel.js`);
    const fetchMock = /** @type {any} */ (globalThis.fetch);
    const opened = () =>
      fetchMock.mock.calls.some((/** @type {any[]} */ entry) =>
        String(entry[0]).includes('/runs/run-1')
      );

    panel.pushFrame({
      type: 'queue',
      status: summary({ manager_state: 'executing_queue' }),
      items: [],
      running_item: item(),
    });
    panel.pushFrame(UNKNOWN_FRAME);
    expect(opened()).toBe(false);

    panel.pushFrame({ type: 'queue', status: summary(), items: [], running_item: null });
    await vi.waitFor(() => expect(opened()).toBe(true));
  });

  /**
   * Every `POST /queue/start` the panel issued, oldest first.
   *
   * @param {any} fetchMock
   * @returns {any[]}
   */
  function startCalls(fetchMock) {
    return fetchMock.mock.calls.filter(
      (/** @type {any[]} */ entry) =>
        String(entry[0]).includes('/queue/start') && entry[1]?.method === 'POST'
    );
  }

  test('a 409 on the start is shown and waited on: no resend, next click carries the new uid', async () => {
    // The refusal the bound start exists to produce. What matters here is what
    // the panel does with it: one request went out, the bridge's sentence is
    // on screen, and NOTHING else leaves the panel. An automatic retry would
    // be the panel deciding the operator would have approved a list they were
    // never shown — the exact substitution the uid was added to prevent.
    //
    // The list the operator looks at next arrives on the stream: that is the
    // panel's only reader of the queue, so there is no second HTTP read to
    // make, and the next click reads the uid of the frame on screen.
    const CONFLICT =
      "the queue has changed since it was approved: the start named queue 'q1', but the " +
      "manager now holds 'q2'. An item has been added, removed or re-ordered in between, " +
      'so the approved list is not the list this start would run. Re-read GET /queue, ' +
      'check what it now holds, and start again with the plan_queue_uid it reports.';

    let refused = false;
    const fetchMock = vi.fn(async (/** @type {any} */ url, /** @type {any} */ init) => {
      const method = init?.method || 'GET';
      if (method === 'POST' && String(url).includes('/queue/start')) {
        if (refused) {
          return { ok: true, status: 200, json: async () => ({ started: true, armed: true }) };
        }
        refused = true;
        return {
          ok: false,
          status: 409,
          json: async () => ({
            detail: {
              code: 'queue_changed_since_approval',
              detail: CONFLICT,
              plan_queue_uid: 'q2',
              expected_plan_queue_uid: 'q1',
            },
          }),
        };
      }
      return { ok: true, status: 200, json: async () => [] };
    });
    vi.stubGlobal('fetch', fetchMock);

    const panel = boot();
    await import(`${BUNDLE}panel.js`);
    const banner = /** @type {any} */ (document.getElementById('queue-banner'));

    panel.pushFrame({
      type: 'queue',
      status: summary({ plan_queue_uid: 'q1', items_in_queue: 1 }),
      items: [item()],
      running_item: null,
    });
    panel.startBtn.click();

    await vi.waitFor(() => expect(banner.textContent).toBe(CONFLICT));
    expect(banner.hidden).toBe(false);
    // Amber, not red: a queue that moved is the bridge working as designed,
    // and the operator has an action — look at the new list and click again.
    expect(banner.className).toContain('banner-warn');
    expect(startCalls(fetchMock)).toHaveLength(1);
    expect(JSON.parse(String(startCalls(fetchMock)[0][1].body))).toEqual({
      expected_plan_queue_uid: 'q1',
    });

    // Several turns of the loop: a scheduled resend would land in one of them.
    for (let turn = 0; turn < 5; turn += 1) {
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
    expect(startCalls(fetchMock)).toHaveLength(1);
    // A refusal is a state, not a receipt: it is still on screen for the look.
    expect(banner.textContent).toBe(CONFLICT);

    // The queue the bridge now holds, delivered the only way the panel reads
    // it. No `GET /queue` is issued — the stream IS the refreshed list.
    panel.pushFrame({
      type: 'queue',
      status: summary({ plan_queue_uid: 'q2', items_in_queue: 2 }),
      items: [item(), item({ item_uid: 'uid-2' })],
      running_item: null,
    });
    expect(
      fetchMock.mock.calls.some((/** @type {any[]} */ entry) => String(entry[0]).endsWith('/queue'))
    ).toBe(false);

    expect(panel.startBtn.disabled).toBe(false);
    panel.startBtn.click();

    await vi.waitFor(() => expect(startCalls(fetchMock)).toHaveLength(2));
    expect(JSON.parse(String(startCalls(fetchMock)[1][1].body))).toEqual({
      expected_plan_queue_uid: 'q2',
    });
    await vi.waitFor(() => expect(banner.textContent).toContain('Queue started'));
  });

  test('an armed abort confirm disarms when the running item goes away', async () => {
    // The confirm refers to a specific run. Leaving it armed would let the
    // next click abort whatever the queue moved on to.
    const panel = boot();
    await import(`${BUNDLE}panel.js`);
    const fetchMock = /** @type {any} */ (globalThis.fetch);

    panel.pushFrame({
      type: 'queue',
      status: summary({ manager_state: 'executing_queue' }),
      items: [],
      running_item: item(),
    });
    panel.abortBtn.click();
    expect(panel.abortBtn.className).toContain('confirm');

    panel.pushFrame({ type: 'queue', status: summary(), items: [], running_item: null });
    expect(panel.abortBtn.className).not.toContain('confirm');

    const before = fetchMock.mock.calls.length;
    panel.abortBtn.click();
    expect(fetchMock.mock.calls.length).toBe(before); // re-arms instead of firing
  });
});

// ---------------------------------------------------------------------------
// The merged panel's shell: three views, one status strip
// ---------------------------------------------------------------------------

/**
 * PLAN and BLUESKY are one panel now, and the shell that holds them together
 * is the part with no pure module behind it: which view is showing, what the
 * tile bar is told about them, and whether picking a run takes the operator to
 * it. All of that only exists once the real markup and the real panel.js are
 * wired together, so these boot the bundle exactly as the browser does.
 */
describe('the merged panel shell', () => {
  const BUNDLE = `${cwd()}/src/osprey/interfaces/bluesky_web/panels/bluesky/`;

  /** Captures the panel's EventSources so a test can push queue frames. */
  const ShellEventSource = fakeEventSourceClass();

  /**
   * Every contribution the panel has posted at the (faked) hub. Untyped on
   * purpose: these assert the WIRE shape, so the test must be able to look at
   * whatever was actually sent.
   *
   * @type {any[]}
   */
  let contributions = [];

  /**
   * Mount the shipped markup and pretend to be inside the web terminal.
   *
   * `contributeHeader` is a strict no-op outside a frame, so a test that wants to
   * see the contribution has to claim both the body class and a distinct parent.
   */
  function mount() {
    const html = readFileSync(`${BUNDLE}index.html`, 'utf-8');
    const body = html.match(/<body>([\s\S]*)<\/body>/);
    if (!body) throw new Error('could not extract <body> from index.html');
    document.body.innerHTML = body[1].replace(/<script[\s\S]*?<\/script>/g, '');
    document.body.classList.add('embedded');
    Object.defineProperty(window, 'parent', {
      configurable: true,
      value: {
        /** @param {any} message */
        postMessage(message) {
          if (message && message.type === 'canopy-host-header-contribution') {
            contributions.push(message.items);
          }
        },
      },
    });
  }

  /**
   * The most recent contribution's items.
   *
   * @returns {any[]}
   */
  function lastContribution() {
    return contributions[contributions.length - 1];
  }

  /** @param {string} id */
  const byId = (id) => /** @type {any} */ (document.getElementById(id));

  /**
   * The panel's one contribution item, asserted alone: a migrated panel sends
   * a single v3 `menu` and nothing else to the tile bar.
   *
   * @returns {{kind: string, id: string, items: Array<{id: string, label: string, disabled?: boolean, danger?: boolean}>}}
   */
  function menuContribution() {
    const items = lastContribution();
    expect(items).toHaveLength(1);
    return items[0];
  }

  /** @param {any} frameObject */
  function pushQueueFrame(frameObject) {
    for (const source of ShellEventSource.opened) {
      if (source.url.includes('/queue/events') && source.onmessage) {
        source.onmessage({ data: JSON.stringify(frameObject) });
      }
    }
  }

  /**
   * Deliver a hub header action exactly as the postMessage bridge would.
   *
   * @param {string} id
   * @param {string} [value]
   */
  function sendHeaderAction(id, value) {
    window.dispatchEvent(
      new MessageEvent('message', {
        data: { type: 'canopy-host-header-action', id, value },
        origin: window.location.origin,
      })
    );
  }

  beforeEach(() => {
    ShellEventSource.opened = [];
    contributions = [];
    vi.resetModules();
    vi.stubGlobal('EventSource', ShellEventSource);
    // A settled world by default: every route answers in its documented shape,
    // and any run the panel follows is terminal, so the results poll runs once
    // and stops instead of outliving the test. Tests that need a live run
    // override this.
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url) => {
        const path = String(url);
        if (path.endsWith('/data')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              columns: [],
              rows: [],
              row_count: 0,
              truncated: false,
              partial: false,
            }),
          };
        }
        if (/\/runs\/[^/]+$/.test(path)) {
          return { ok: true, status: 200, json: async () => ({ id: 'run', status: 'completed' }) };
        }
        return { ok: true, status: 200, json: async () => [] };
      })
    );
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    document.body.innerHTML = '';
    document.body.classList.remove('embedded');
  });

  /** Which of the three view containers is on screen. */
  function visibleViews() {
    return ['plans', 'queue', 'results'].filter((id) => !byId(`view-${id}`).hidden);
  }

  test('while nothing has answered, both panes say so; then the first plan shows', async () => {
    /** @type {(value: any) => void} */
    let answerPlans = () => {};
    vi.stubGlobal(
      'fetch',
      vi.fn((url) =>
        String(url).endsWith('/plans')
          ? new Promise((resolve) => {
              answerPlans = resolve;
            })
          : Promise.resolve({ ok: true, status: 200, json: async () => ({}) })
      )
    );
    mount();
    await import(`${BUNDLE}panel.js`);
    // No blank panes: the list is loading, and the detail pane names the
    // queue's state — the halts are live — and offers Retry.
    expect(byId('plan-tree').hidden).toBe(true);
    expect(byId('plan-list-state').textContent).toContain('Loading plans');
    const empty = byId('detail-empty');
    expect(empty.hidden).toBe(false);
    expect(byId('detail-body').hidden).toBe(true);
    expect(empty.querySelector('.osprey-state-message').textContent).toBe(
      'Connecting to the queue server'
    );
    expect(empty.textContent).toContain('Stop and Abort are live while this connects.');
    expect(empty.querySelector('button').textContent).toBe('Retry');

    answerPlans({
      ok: true,
      status: 200,
      json: async () => [{ name: 'orm', provenance: 'shipped', description: '' }],
    });
    // The first plan is auto-selected once the list lands: the state goes, the detail comes.
    await vi.waitFor(() => expect(byId('detail-body').hidden).toBe(false));
    expect(empty.hidden).toBe(true);
    expect(byId('plan-list-state').hidden).toBe(true);
    expect(byId('plan-tree').textContent).toContain('orm');
  });

  test('an unreachable bridge says so in the detail pane, and Retry dials again', async () => {
    const fetchMock = vi.fn(async (/** @type {any} */ url) =>
      String(url).endsWith('/plans')
        ? { ok: false, status: 502, json: async () => ({ detail: 'bridge unreachable' }) }
        : { ok: true, status: 200, json: async () => ({}) }
    );
    vi.stubGlobal('fetch', fetchMock);
    mount();
    await import(`${BUNDLE}panel.js`);
    const empty = byId('detail-empty');
    await vi.waitFor(() =>
      expect(empty.querySelector('.osprey-state-message').textContent).toBe(
        'Queue server unreachable'
      )
    );
    expect(empty.textContent).toContain('Stop and Abort are still sent when you click them.');
    // The status code is a technical detail, not page content.
    expect(empty.textContent).not.toContain('502');
    expect(byId('plan-list-state').textContent).toContain('No plans available.');

    const queueStreams = () =>
      ShellEventSource.opened.filter((source) => source.url.includes('/queue/events')).length;
    const planReads = () =>
      fetchMock.mock.calls.filter(([url]) => String(url).endsWith('/plans')).length;
    const streamsBefore = queueStreams();
    const readsBefore = planReads();
    empty.querySelector('button').click();
    expect(queueStreams()).toBe(streamsBefore + 1);
    expect(planReads()).toBe(readsBefore + 1);
  });

  test('a manager the bridge cannot read is unreachable too, with the err chip', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(
        (url) =>
          new Promise((resolve) => {
            // The plan read never answers; the queue frame decides the state.
            if (!String(url).endsWith('/plans')) {
              resolve({ ok: true, status: 200, json: async () => ({}) });
            }
          })
      )
    );
    mount();
    await import(`${BUNDLE}panel.js`);
    pushQueueFrame({ type: 'queue', status: { available: false, reason: 'manager_unreachable' } });
    expect(byId('detail-empty').querySelector('.osprey-state-message').textContent).toBe(
      'Queue server unreachable'
    );
    expect(byId('queue-state-chip').className).toBe('osprey-chip osprey-chip--err');
    // The bridge's reason stays off the page.
    expect(byId('detail-empty').textContent).not.toContain('manager_unreachable');
  });

  test('exactly one view shows at a time, and Plans is the one on boot', async () => {
    mount();
    await import(`${BUNDLE}panel.js`);
    expect(visibleViews()).toEqual(['plans']);
    expect(byId('view-tab-plans').getAttribute('aria-pressed')).toBe('true');
  });

  test('the toolbar switcher switches views, and presses the one showing', async () => {
    mount();
    await import(`${BUNDLE}panel.js`);

    byId('view-tab-queue').click();
    expect(visibleViews()).toEqual(['queue']);
    expect(byId('view-tab-queue').getAttribute('aria-pressed')).toBe('true');
    expect(byId('view-tab-plans').getAttribute('aria-pressed')).toBe('false');

    byId('view-tab-results').click();
    expect(visibleViews()).toEqual(['results']);
    // The switcher is the panel's own: the hub's retired nav action does nothing.
    sendHeaderAction('view', 'plans');
    expect(visibleViews()).toEqual(['results']);
  });

  test('the tile bar gets ONE v3 menu: the two Clears, live with their counts', async () => {
    mount();
    await import(`${BUNDLE}panel.js`);

    // Before anything is read both are dead, and neither claims a count.
    expect(menuContribution()).toEqual({
      kind: 'menu',
      id: MENU_ID,
      items: [
        {
          id: MENU_ENTRY.clearQueue,
          label: 'Clear waiting plans…',
          disabled: true,
          danger: true,
        },
        { id: MENU_ENTRY.clearHistory, label: 'Clear history…', disabled: true, danger: true },
      ],
    });

    pushQueueFrame({
      type: 'queue',
      status: summary({ items_in_queue: 2 }),
      items: [item(), item({ item_uid: 'uid-2' })],
      running_item: null,
    });
    const [clearQueue] = menuContribution().items;
    expect(clearQueue).toMatchObject({ label: 'Clear waiting plans (2)…', disabled: false });

    // No legacy kind, on any view: no nav, no search, no text.
    for (const view of ['queue', 'results', 'plans']) {
      byId(`view-tab-${view}`).click();
      expect(lastContribution().map((entry) => entry.kind)).toEqual(['menu']);
    }
    // An entry the menu did not list is ignored, whatever frame sent it.
    sendHeaderAction(MENU_ID, 'nonsense');
    expect(visibleViews()).toEqual(['plans']);
  });

  test('a menu pick arms its Clear on the Queue view', async () => {
    mount();
    await import(`${BUNDLE}panel.js`);
    pushQueueFrame({
      type: 'queue',
      status: summary({ items_in_queue: 1 }),
      items: [item()],
      running_item: null,
    });
    sendHeaderAction(MENU_ID, MENU_ENTRY.clearQueue);
    expect(visibleViews()).toEqual(['queue']);
    expect(byId('clear-note').hidden).toBe(false);
    expect(byId('clear-note').textContent).toContain('the waiting plan');
  });

  test('the plan sidebar opens on Plans; off Plans its toggle is disabled in place', async () => {
    mount();
    await import(`${BUNDLE}panel.js`);
    const sidebar = byId('plan-sidebar');
    const toggle = byId('plan-sidebar-toggle');
    expect(sidebar.dataset.open).toBe('true');
    expect(toggle.disabled).toBe(false);
    expect(toggle.getAttribute('aria-expanded')).toBe('true');
    expect(toggle.getAttribute('aria-controls')).toBe('plan-sidebar');
    expect(toggle.title).toBe('Hide sidebar');
    expect(toggle.dataset.tip).toBeUndefined();
    // Always the toolbar's first control.
    expect(toggle.parentElement.firstElementChild).toBe(toggle);

    for (const view of ['queue', 'results']) {
      byId(`view-tab-${view}`).click();
      // Still in its slot, so the switcher beside it never shifts.
      expect(toggle.closest('[hidden]')).toBeNull();
      expect(toggle.disabled).toBe(true);
      // The reason is its tooltip; the tooltip layer reads `data-tip` first.
      expect(toggle.dataset.tip).toBe('The plan list belongs to Plans');
      expect(sidebar.dataset.open).toBe('false');
    }

    byId('view-tab-plans').click();
    expect(toggle.disabled).toBe(false);
    expect(toggle.dataset.tip).toBeUndefined();
    expect(sidebar.dataset.open).toBe('true');
    // Those were automatic: nothing was stored for the operator.
    expect(localStorage.getItem('osprey-plan-sidebar-width')).toBeNull();
  });

  test('the operator’s own toggle is kept, and the filter sits atop the list', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url) =>
        String(url).endsWith('/plans')
          ? {
              ok: true,
              status: 200,
              json: async () => [
                { name: 'grid_scan', provenance: 'shipped', description: '' },
                { name: 'orm', provenance: 'shipped', description: '' },
              ],
            }
          : { ok: true, status: 200, json: async () => ({}) }
      )
    );
    try {
      mount();
      await import(`${BUNDLE}panel.js`);
      await vi.waitFor(() => expect(byId('plan-tree').textContent).toContain('grid_scan'));

      // The filter is the sidebar's own control, at the top of the list.
      const search = byId('plan-search');
      expect(search.closest('#plan-sidebar')).not.toBeNull();
      expect(search.closest('.osprey-search-field')).not.toBeNull();
      search.value = 'orm';
      search.dispatchEvent(new Event('input'));
      expect(byId('plan-tree').textContent).not.toContain('grid_scan');
      expect(byId('plan-tree').textContent).toContain('orm');
      search.value = 'nothing-matches';
      search.dispatchEvent(new Event('input'));
      expect(byId('plan-list-state').textContent).toContain('No plan matches the filter.');

      byId('plan-sidebar-toggle').click();
      expect(byId('plan-sidebar').dataset.open).toBe('false');
      expect(JSON.parse(localStorage.getItem('osprey-plan-sidebar-width') || '{}')).toMatchObject({
        collapsed: true,
      });
    } finally {
      localStorage.clear();
    }
  });

  test('picking a run in the Queue view opens the Results view on it', async () => {
    mount();
    await import(`${BUNDLE}panel.js`);
    byId('view-tab-queue').click();

    pushQueueFrame({
      type: 'queue',
      status: summary({ items_in_queue: 1 }),
      items: [item()],
      running_item: null,
    });
    const row = /** @type {any} */ (byId('queue-items').querySelector('button.queue-label'));
    expect(row).not.toBeNull();
    row.click();

    expect(visibleViews()).toEqual(['results']);
    // And the selection is reflected back in the queue list it came from.
    expect(byId('queue-items').querySelector('.queue-row.selected')).not.toBeNull();
  });

  test('a ?run_id= deep link still selects the run and opens Results', async () => {
    mount();
    window.history.replaceState({}, '', '/bluesky/?run_id=run-deep');
    try {
      await import(`${BUNDLE}panel.js`);
      expect(visibleViews()).toEqual(['results']);
      const calls = /** @type {any} */ (globalThis.fetch).mock.calls;
      /** @type {string[]} */
      const asked = calls.map((/** @type {any[]} */ call) => String(call[0]));
      expect(asked.some((url) => url.includes('/runs/run-deep'))).toBe(true);
    } finally {
      window.history.replaceState({}, '', '/');
    }
  });

  test('the Results button carries a marker while data arrives for an unwatched run', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url) => {
        const path = String(url);
        if (path.endsWith('/runs/run-1')) {
          return { ok: true, status: 200, json: async () => ({ id: 'run-1', status: 'running' }) };
        }
        if (path.endsWith('/runs/run-1/data')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              columns: [{ name: 'x', unit: null }],
              rows: [[1]],
              row_count: 1,
              truncated: false,
              partial: true,
            }),
          };
        }
        return { ok: true, status: 200, json: async () => [] };
      })
    );
    mount();
    await import(`${BUNDLE}panel.js`);
    const results = byId('view-tab-results');

    byId('view-tab-queue').click();
    pushQueueFrame({
      type: 'queue',
      status: summary({ items_in_queue: 1 }),
      items: [item()],
      running_item: null,
    });
    /** @type {any} */ (byId('queue-items').querySelector('button.queue-label')).click();
    // Selecting opened Results, so no marker: the operator IS watching. Wait
    // for the first poll to land, which is what starts the polling.
    await vi.waitFor(() => expect(byId('data-card').hidden).toBe(false));
    expect(results.textContent).toBe('Results');

    // Walk away while it is still filling in.
    byId('view-tab-queue').click();
    expect(results.textContent).toBe('Results •');

    // Coming back clears it.
    results.click();
    expect(results.textContent).toBe('Results');
  });

  test('a run finishing with nothing selected fills Results without switching tabs', async () => {
    // The regression this pins: a fast run completes between two glances, and
    // nothing followed it — the Results view sat on its empty
    // state while the finished run's row waited in the Completed-runs card on
    // the other tab.
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url) => {
        const path = String(url);
        if (path.endsWith('/runs/run-1')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ id: 'run-1', status: 'completed', plan_name: 'grid_scan' }),
          };
        }
        if (path.endsWith('/runs/run-1/data')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              columns: [{ name: 'x', unit: null }],
              rows: [[1]],
              row_count: 1,
              truncated: false,
              partial: false,
            }),
          };
        }
        if (path.endsWith('/runs/run-1/figure')) {
          return { ok: true, status: 200, json: async () => ({ panels: [], partial: false }) };
        }
        if (path.endsWith('/runs')) {
          return {
            ok: true,
            status: 200,
            json: async () => [{ id: 'run-1', status: 'completed', plan_name: 'grid_scan' }],
          };
        }
        return { ok: true, status: 200, json: async () => [] };
      })
    );
    mount();
    await import(`${BUNDLE}panel.js`);

    byId('view-tab-queue').click();
    pushQueueFrame({
      type: 'queue',
      status: summary({ manager_state: 'executing_queue', running_item_uid: 'uid-1' }),
      items: [],
      running_item: item(),
    });
    pushQueueFrame({
      type: 'queue',
      status: summary({ items_in_history: 1, plan_history_uid: 'h2' }),
      items: [],
      running_item: null,
    });

    // The finished run is followed: its record lands in the Results view...
    await vi.waitFor(() => expect(byId('results-empty').hidden).toBe(true));
    await vi.waitFor(() => expect(byId('data-card').hidden).toBe(false));
    // ...without yanking the operator off the tab they were on.
    expect(visibleViews()).toEqual(['queue']);
    // The Completed-runs card marks the same run selected once history lands.
    await vi.waitFor(() =>
      expect(byId('history-items').querySelector('.queue-row.selected')).not.toBeNull()
    );
  });

  test('the two halts are live on every view while a plan is moving', async () => {
    mount();
    await import(`${BUNDLE}panel.js`);
    pushQueueFrame({
      type: 'queue',
      status: summary({ manager_state: 'executing_queue', running_item_uid: 'uid-r' }),
      items: [],
      running_item: item({ item_uid: 'uid-r' }),
    });
    for (const view of ['plans', 'queue', 'results']) {
      byId(`view-tab-${view}`).click();
      expect(byId('stop-btn').disabled, `stop dead on ${view}`).toBe(false);
      expect(byId('abort-btn').disabled, `abort dead on ${view}`).toBe(false);
      // Not merely enabled — actually on screen, i.e. outside the hidden views.
      expect(byId('stop-btn').closest('[hidden]'), `stop hidden on ${view}`).toBeNull();
      expect(byId('abort-btn').closest('[hidden]'), `abort hidden on ${view}`).toBeNull();
    }
  });

  test('before the first frame the halts are live on every view — doubt shows them', async () => {
    mount();
    await import(`${BUNDLE}panel.js`);
    for (const view of ['plans', 'queue', 'results']) {
      byId(`view-tab-${view}`).click();
      expect(byId('stop-btn').closest('[hidden]'), `stop hidden on ${view}`).toBeNull();
      expect(byId('abort-btn').closest('[hidden]'), `abort hidden on ${view}`).toBeNull();
      expect(byId('stop-btn').disabled, `stop dead on ${view}`).toBe(false);
      expect(byId('abort-btn').disabled, `abort dead on ${view}`).toBe(false);
    }
  });

  test('a dormant queue keeps its controls on the Queue view only', async () => {
    mount();
    await import(`${BUNDLE}panel.js`);
    pushQueueFrame({ type: 'queue', status: summary(), items: [], running_item: null });

    byId('view-tab-queue').click();
    for (const id of ['start-btn', 'stop-btn', 'abort-btn']) {
      expect(byId(id).closest('[hidden]'), `${id} hidden on queue`).toBeNull();
    }
    for (const view of ['plans', 'results']) {
      byId(`view-tab-${view}`).click();
      for (const id of ['start-btn', 'stop-btn', 'abort-btn']) {
        expect(byId(id).closest('[hidden]'), `${id} shown on ${view}`).not.toBeNull();
      }
      // The chip stays: the queue's state is never a view switch away.
      expect(byId('queue-state-chip').closest('[hidden]')).toBeNull();
    }
  });

  test('start shows on the Queue view alone, even while a plan is moving', async () => {
    mount();
    await import(`${BUNDLE}panel.js`);
    pushQueueFrame({
      type: 'queue',
      status: summary({ manager_state: 'executing_queue', running_item_uid: 'uid-r' }),
      items: [],
      running_item: item({ item_uid: 'uid-r' }),
    });
    byId('view-tab-plans').click();
    expect(byId('start-btn').closest('[hidden]')).not.toBeNull();
    byId('view-tab-queue').click();
    expect(byId('start-btn').closest('[hidden]')).toBeNull();
    // The one primary button of the toolbar.
    expect(byId('start-btn').classList.contains('primary')).toBe(true);
  });
});
