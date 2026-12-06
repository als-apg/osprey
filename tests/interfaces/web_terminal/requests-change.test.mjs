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
  ATTACHED_LABEL,
  CHANGE_ENDED,
  CHANGE_NEEDS_ACCESS,
  CHANGE_NEXT_RECEIVER,
  CHANGE_NEXT_SENDER,
  NOT_ATTACHED,
} from '../../../src/osprey/interfaces/web_terminal/static/js/requests-client.js';
import {
  changeBlock,
  changeMark,
  externalLink,
  openLink,
  sessionBlock,
  sessionSummary,
  factsBlock,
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

  test('the sender reads the next step and gets Open, saying it needs repository access', () => {
    const nodes = changeBlock(machine(), SENDER);
    expect(facts(nodes)).toEqual({
      Edit: EDIT,
      Next: CHANGE_NEXT_SENDER,
      Review: `Open${CHANGE_NEEDS_ACCESS}`,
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

  test('a closed thread whose change is not closed yet gives no next step', () => {
    for (const cause of ['declined', 'withdrawn', 'closed', 'lifted']) {
      for (const caller of [RECEIVER, SENDER]) {
        const nodes = changeBlock(machine({ sender: 'dave', state: 'closed', cause }), caller);
        const got = facts(nodes);
        expect(got.State).toBe(CHANGE_ENDED);
        expect(got.Next).toBeUndefined();
        expect(nodes[1].textContent).not.toContain('Merge');
      }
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

describe('sessionBlock', () => {
  const request = { id: 'p1', sender: 'alice', session_attached: true };
  const NOW = new Date('2026-12-03T12:00:00Z');
  const READ = {
    state: /** @type {'ok'} */ ('ok'),
    turns: [
      { role: 'user', text: 'Read **SR:DCCT** once.', at: '' },
      { role: 'assistant', text: '`SR:DCCT` reads **499 mA**.', at: '' },
      { role: 'user', text: 'Thanks.', at: '' },
      { role: 'assistant', text: 'ok', at: '' },
    ],
    truncated: false,
    steps: 4,
  };

  test('one collapsed block whose summary counts the turns and says read-only', () => {
    const [box] = sessionBlock(request, READ, NOW);
    expect(box.tagName).toBe('DETAILS');
    expect(/** @type {HTMLDetailsElement} */ (box).open).toBe(false);
    expect(box.querySelector('summary')?.textContent).toBe(
      `${ATTACHED_LABEL} · 2 turns · read-only`
    );
  });

  test('the summary before the read, and when it failed', () => {
    expect(sessionSummary(null)).toBe(`${ATTACHED_LABEL} · read-only`);
    expect(sessionSummary({ state: 'failed', message: 'x' })).toBe(
      `${ATTACHED_LABEL} · not readable · read-only`
    );
    expect(sessionSummary({ ...READ, turns: READ.turns.slice(0, 2) })).toBe(
      `${ATTACHED_LABEL} · 1 turn · read-only`
    );
  });

  test("the sender's turn stays text; the agent's goes through the chat's renderer", () => {
    const [box] = sessionBlock(request, READ, NOW);
    const [user, agent] = box.querySelectorAll('.rq-turn-text');
    expect(user.textContent).toBe('Read **SR:DCCT** once.');
    expect(user.classList.contains('osprey-md-rendered')).toBe(false);
    expect(agent.classList.contains('osprey-md-rendered')).toBe(true);
  });

  test('drawn open when the view says so, and the toggle is reported', () => {
    /** @type {boolean[]} */
    const heard = [];
    const [box] = sessionBlock(request, READ, NOW, {
      open: true,
      onToggle: (open) => heard.push(open),
    });
    const details = /** @type {HTMLDetailsElement} */ (box);
    expect(details.open).toBe(true);
    details.open = false;
    details.dispatchEvent(new Event('toggle'));
    expect(heard.at(-1)).toBe(false);
  });

  test('no session attached is one muted line', () => {
    const [line] = sessionBlock({ ...request, session_attached: false }, null, NOW);
    expect(line.className).toBe('rq-session-none');
    expect(line.textContent).toBe(NOT_ATTACHED);
  });

  test('an agent-filed thread draws nothing there: the agent never attaches one', () => {
    expect(
      sessionBlock({ ...request, session_attached: false, origin: 'agent' }, null, NOW)
    ).toEqual([]);
  });
});

describe('factsBlock', () => {
  /** @param {HTMLElement[]} nodes */
  const rows = (nodes) => {
    const dts = [...nodes[0].querySelectorAll('dt')].map((n) => n.textContent);
    const dds = [...nodes[0].querySelectorAll('dd')].map((n) => n.textContent);
    return Object.fromEntries(dts.map((k, i) => [k, dds[i]]));
  };

  test('an Access offer reads in plain words; only the tool id is code', () => {
    const nodes = factsBlock({
      facts: { tool: 'mcp__control__channel_write', reason: 'readonly_run' },
    });
    expect(rows(nodes)).toEqual({
      Tool: 'mcp__control__channel_write',
      'Refused because': 'Deployment runs read-only',
    });
    const codes = [...nodes[0].querySelectorAll('code')].map((n) => n.textContent);
    expect(codes).toEqual(['mcp__control__channel_write']);
  });

  test('a limit refusal reads in plain words', () => {
    const nodes = factsBlock({
      facts: { channel: 'SR:HCM1:SP', attempted_value: 14, violation_type: 'MAX_EXCEEDED' },
    });
    expect(rows(nodes)).toEqual({
      Channel: 'SR:HCM1:SP',
      'Requested value': '14',
      'Refused because': 'Above the upper limit',
    });
  });

  test('an unknown fact shows as it is; an empty one and no facts draw nothing', () => {
    expect(rows(factsBlock({ facts: { panel: 'orbit', tool: null } }))).toEqual({
      Panel: 'orbit',
    });
    expect(factsBlock({ facts: { tool: null } })).toEqual([]);
    expect(factsBlock({ facts: {} })).toEqual([]);
  });
});
