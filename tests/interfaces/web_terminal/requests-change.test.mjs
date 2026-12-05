/**
 * Unit tests for a Machine data request's prepared limit change
 * (`requests-change.js`): the detail block per `change` shape and reader, the
 * Open link, the shared new-tab link and the list row's marker. The dialog that
 * places them has its own file (`requests-dialog.test.mjs`).
 *
 * happy-dom environment (vitest.config.js):
 *   npx vitest run tests/interfaces/web_terminal/requests-change.test.mjs
 */

import { test, expect, describe } from 'vitest';

import {
  CHANGE_NEXT_RECEIVER,
  CHANGE_NEXT_SENDER,
} from '../../../src/osprey/interfaces/web_terminal/static/js/requests-client.js';
import {
  changeBlock,
  changeMark,
  externalLink,
  openLink,
} from '../../../src/osprey/interfaces/web_terminal/static/js/requests-change.js';

const URL_ = 'https://github.com/acme/machine/pull/1';
const EDIT = 'max_value of SR:HCM1:SP: 12 → 14';
const RECEIVER = { receiver: true, login: 'carol' };
const SENDER = { receiver: false, login: 'alice' };

/** @param {object} over */
const change = (over) => ({
  prepared: null,
  field: null,
  old: null,
  new: null,
  skipped: null,
  closed: null,
  error: null,
  ...over,
});
const PREPARED = change({ prepared: URL_, field: 'max_value', old: 12, new: 14 });

/** @param {object} over */
const machine = (over = {}) => ({
  id: 'r1',
  kind: 'machine_data',
  sender: 'alice',
  state: 'open',
  subject_key: 'SR:HCM1:SP',
  change: PREPARED,
  ...over,
});

/** @param {HTMLElement[]} nodes */
function facts(nodes) {
  const block = nodes[1];
  return Object.fromEntries(
    [...block.querySelectorAll('dt')].map((dt) => [
      dt.textContent,
      /** @type {HTMLElement} */ (dt.nextElementSibling).textContent,
    ])
  );
}

/** @param {HTMLElement[]} nodes */
function note(nodes) {
  return nodes[1].querySelector('.rq-change-note')?.textContent;
}

describe('changeBlock', () => {
  test('no change draws nothing', () => {
    expect(changeBlock(machine({ change: null }), RECEIVER)).toEqual([]);
    expect(changeBlock(machine({ change: change({}) }), RECEIVER)).toEqual([]);
  });

  test('a section heading, then the block', () => {
    const [heading, block] = changeBlock(machine(), SENDER);
    expect(heading.className).toBe('rq-section');
    expect(heading.textContent).toBe('Limit change');
    expect(block.className).toBe('rq-change');
  });

  test('a receiver reads the next step; Open is in the foot, not repeated here', () => {
    const nodes = changeBlock(machine({ sender: 'dave' }), RECEIVER);
    expect(facts(nodes)).toEqual({
      Edit: EDIT,
      Next: CHANGE_NEXT_RECEIVER,
    });
    expect(nodes[1].querySelector('a')).toBeNull();
  });

  test('the sender reads the next step and gets Open in the block', () => {
    const nodes = changeBlock(machine(), SENDER);
    expect(facts(nodes)).toEqual({
      Edit: EDIT,
      Next: CHANGE_NEXT_SENDER,
      Review: 'Open',
    });
    const link = /** @type {HTMLAnchorElement} */ (nodes[1].querySelector('a'));
    expect(link.getAttribute('href')).toBe(URL_);
  });

  test('a receiver who sent it gets Open in the block', () => {
    const nodes = changeBlock(machine({ sender: 'carol' }), RECEIVER);
    expect(facts(nodes).Review).toBe('Open');
  });

  test('a closed change says what closing it found, with Open to read it', () => {
    for (const [closed, line] of [
      ['closed', 'The prepared change was closed.'],
      ['was_closed', 'The prepared change was already closed.'],
      ['was_merged', 'The prepared change was already merged.'],
    ]) {
      const request = machine({
        sender: 'dave',
        state: 'closed',
        cause: 'declined',
        change: { ...PREPARED, closed },
      });
      expect(facts(changeBlock(request, RECEIVER))).toEqual({
        Edit: EDIT,
        State: line,
        Review: 'Open',
      });
    }
  });

  test('a failure after preparing is shown beside the change', () => {
    const request = machine({ change: { ...PREPARED, error: 'the forge did not answer' } });
    expect(facts(changeBlock(request, SENDER))['Last attempt']).toBe(
      'the forge did not answer. Retried every minute.'
    );
  });

  test('a skipped request says why, with no link', () => {
    const nodes = changeBlock(
      machine({ change: change({ skipped: 'SR:HCM1:SP is not in the limits' }) }),
      RECEIVER
    );
    expect(note(nodes)).toBe('No change prepared: SR:HCM1:SP is not in the limits');
    expect(nodes[1].querySelector('a, dl')).toBeNull();
  });

  test('a failure before anything was prepared says it is retried', () => {
    const nodes = changeBlock(
      machine({ change: change({ error: 'the repository could not be read' }) }),
      RECEIVER
    );
    expect(note(nodes)).toBe(
      'No change prepared yet: the repository could not be read. Retried every minute.'
    );
  });

  test('a non-http URL draws no link', () => {
    for (const bad of ['javascript:alert(1)', 'data:text/html,x', 'not a url']) {
      const nodes = changeBlock(machine({ change: { ...PREPARED, prepared: bad } }), SENDER);
      expect(nodes[1].querySelector('a')).toBeNull();
      expect(facts(nodes).Edit).toBe(EDIT);
    }
  });
});

describe('links', () => {
  test('openLink is a link button to the change, in a new tab', () => {
    const link = openLink(machine(), true);
    expect(link.tagName).toBe('A');
    expect(link.getAttribute('href')).toBe(URL_);
    expect(link.target).toBe('_blank');
    expect(link.rel).toBe('noopener noreferrer');
    expect(link.className).toBe('osprey-btn primary');
    expect(link.dataset.action).toBe('open');
    expect(link.textContent).toBe('Open');
    expect(openLink(machine(), false).className).toBe('osprey-btn');
  });

  test('openLink has no target for a non-http URL', () => {
    const link = openLink(
      machine({ change: { ...PREPARED, prepared: 'javascript:alert(1)' } }),
      true
    );
    expect(link.hasAttribute('href')).toBe(false);
  });

  test('externalLink opens in a new tab and hands the page nothing', () => {
    const link = externalLink('https://tracker.example/issues/7', 'issue 7');
    expect(link.getAttribute('href')).toBe('https://tracker.example/issues/7');
    expect(link.target).toBe('_blank');
    expect(link.rel).toBe('noopener noreferrer');
    expect(link.textContent).toBe('issue 7');
    expect(externalLink('', 'x').hasAttribute('href')).toBe(false);
  });
});

describe('changeMark', () => {
  test('marks an open request whose change is open, nothing else', () => {
    expect(changeMark(machine())).toEqual(['change prepared']);
    expect(changeMark(machine({ state: 'closed', cause: 'lifted' }))).toEqual([]);
    expect(changeMark(machine({ change: { ...PREPARED, closed: 'closed' } }))).toEqual([]);
    expect(changeMark(machine({ change: change({ skipped: 'why' }) }))).toEqual([]);
    expect(changeMark(machine({ change: null }))).toEqual([]);
  });
});
