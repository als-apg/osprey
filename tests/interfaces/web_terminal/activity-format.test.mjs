// @ts-check
/**
 * Unit tests for activity-format.js — how an agent_activity frame is worded.
 * Covers the get_screen_record row (a read of the operator's window): the
 * screen or tool read by name, a header that named neither, each reason the
 * window was unavailable, and the proxy's own error and unanswered. Covers the
 * set_workspace row for a tool opened with or without a record.
 *
 *   npx vitest run tests/interfaces/web_terminal/activity-format.test.mjs
 */

import { test, expect, describe } from 'vitest';

import {
  AGENT_ACTIVITY_FRAME,
  RECORD_TOOL,
  WORKSPACE_TOOL,
  formatActivity,
} from '../../../src/osprey/interfaces/web_terminal/static/js/activity-format.js';

/** Catalog labels the way the session page resolves them. */
const opts = () => ({
  /** @param {string} id */
  labelOf: (id) => (id === 'canopy' ? 'SCREENS' : id),
});

/**
 * A history row for one window read, as routes/workspace_activity.py records it.
 * @param {object | undefined} record
 * @returns {any}
 */
function readFrame(record) {
  return {
    type: AGENT_ACTIVITY_FRAME,
    tool: RECORD_TOOL,
    target: { kind: 'panel', panel: 'canopy', record },
    ts: 1,
  };
}

/**
 * A history row for one batch, as routes/workspace_activity.py records it.
 * @param {object} workspace
 * @returns {any}
 */
function batchFrame(workspace) {
  return {
    type: AGENT_ACTIVITY_FRAME,
    tool: WORKSPACE_TOOL,
    target: { kind: 'panel', panel: 'canopy', workspace },
    ts: 1,
  };
}

describe('get_screen_record rows', () => {
  test('the tool name matches the one the proxy records', () => {
    expect(RECORD_TOOL).toBe('get_screen_record');
  });

  test.each([
    [
      'screen with title and ref',
      { status: 'read', screen: { category: 'library', id: 'sr/rf', title: 'SR RF' } },
      'SR RF (library/sr/rf)',
    ],
    [
      'screen with no title',
      { status: 'read', screen: { category: 'drafts', id: 'x' } },
      'drafts/x',
    ],
    ['screen with no category', { status: 'read', screen: { id: 'x', title: 'X' } }, 'X (x)'],
    ['screen with a title alone', { status: 'read', screen: { title: 'X' } }, 'X'],
    ['header named no screen', { status: 'read' }, 'the open screen'],
    [
      'tool with live data',
      { status: 'read', tool: { id: 'waveform', title: 'Orbit' }, mode: 'live' },
      'Orbit (waveform)',
    ],
    [
      'tool while paused',
      { status: 'read', tool: { id: 'trace', title: 'Beam' }, mode: 'paused' },
      'Beam (trace)',
    ],
    [
      'tool with recorded data',
      { status: 'read', tool: { id: 'waveform', title: 'Orbit' }, mode: 'recorded' },
      'Orbit (waveform), recorded data',
    ],
    ['tool with no title', { status: 'read', tool: { id: 'trace' } }, 'trace'],
    ['header named no tool', { status: 'read', tool: {} }, 'the open tool'],
    [
      'no window',
      { status: 'unavailable', reason: 'no_window' },
      'the open screen (unavailable: no_window)',
    ],
    [
      'window hidden',
      { status: 'unavailable', reason: 'window_hidden' },
      'the open screen (unavailable: window_hidden)',
    ],
    [
      'not a screen',
      { status: 'unavailable', reason: 'not_a_screen' },
      'the open screen (unavailable: not_a_screen)',
    ],
    [
      'no answer',
      { status: 'unavailable', reason: 'no_answer' },
      'the open screen (unavailable: no_answer)',
    ],
    [
      'capture failed',
      { status: 'unavailable', reason: 'capture_failed' },
      'the open screen (unavailable: capture_failed)',
    ],
    ['unavailable, reason not shown', { status: 'unavailable' }, 'the open screen (unavailable)'],
    ['tool error', { status: 'error' }, 'the open screen (error)'],
    ['unanswered', { status: 'unanswered' }, 'the open screen (unanswered)'],
    ['no record at all', undefined, 'the open screen (unanswered)'],
  ])('%s', (_name, record, subject) => {
    expect(formatActivity(readFrame(record), opts())).toEqual({
      verb: 'agent read SCREENS',
      subject,
    });
  });

  test('without a catalog label the panel id is shown', () => {
    expect(formatActivity(readFrame({ status: 'read' }), {}).verb).toBe('agent read canopy');
  });

  test('agent strings come back as plain text, unchanged', () => {
    const title = '<img src=x onerror=alert(1)>';
    const { subject } = formatActivity(readFrame({ status: 'read', screen: { title } }), opts());
    expect(subject).toBe(title);
    const tool = formatActivity(readFrame({ status: 'read', tool: { title } }), opts());
    expect(tool.subject).toBe(title);
  });

  test('a set_workspace row is still worded as a batch', () => {
    const frame = batchFrame({ commands: [{ cmd: 'close_all' }], status: 'done' });
    expect(formatActivity(frame, opts())).toEqual({
      verb: 'agent sent SCREENS',
      subject: 'close all (done)',
    });
  });
});

describe('set_workspace rows for open_tool', () => {
  const open = { cmd: 'open_tool', key: 'waveform' };

  test.each([
    ['no record', open, 'open tool waveform (done)'],
    [
      'a record with live data',
      { ...open, record: { n: 2, entry: '20261224-orbit', show: 'live' } },
      'open tool waveform from record 2 of entry 20261224-orbit with live data (done)',
    ],
    [
      'a record with its recorded data',
      { ...open, record: { n: 1, entry: 'e-1', show: 'recorded' } },
      'open tool waveform from record 1 of entry e-1 with recorded data (done)',
    ],
    [
      'a record, how it is shown not named',
      { ...open, record: { n: 1, entry: 'e-1' } },
      'open tool waveform from record 1 of entry e-1 (done)',
    ],
  ])('%s', (_name, command, subject) => {
    const frame = batchFrame({ commands: [command], status: 'done' });
    expect(formatActivity(frame, opts())).toEqual({ verb: 'agent sent SCREENS', subject });
  });

  test('a refused batch names the record and the reason', () => {
    const command = { ...open, record: { n: 1, entry: '<b>e</b>', show: 'live' } };
    const frame = batchFrame({ commands: [command], status: 'refused', reason: 'no_window' });
    expect(formatActivity(frame, opts()).subject).toBe(
      'open tool waveform from record 1 of entry <b>e</b> with live data (refused: no_window)'
    );
  });
});
