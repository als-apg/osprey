// @ts-check
/**
 * The Agent pane's edge tab (agent-edge-tab.js):
 *   npx vitest run tests/interfaces/web_terminal/agent-edge-tab.test.mjs
 *
 * The fixture is the workspace box and the tab from index.html. The open
 * function is a spy passed in, as app.js passes showAgentPane. The chat bus
 * (chat-events.js) and the storage scope are the real modules.
 * vi.resetModules() + dynamic import gives each test a fresh bus and fresh
 * module state. jsdom lays nothing out, so the workspace's box is stubbed
 * where a drag measures it.
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

import { byId, qs } from '../_support/dom.mjs';

const JS = '../../../src/osprey/interfaces/web_terminal/static/js';

/** @type {typeof import('../../../src/osprey/interfaces/web_terminal/static/js/chat-events.js')} */
let chatEvents;
/** @type {typeof import('../../../src/osprey/interfaces/web_terminal/static/js/agent-edge-tab.js')} */
let edgeTab;

const PAGE_HTML = `
    <div class="main-container" id="workspace">
      <button class="agent-edge-tab" id="agent-edge-tab" type="button"
              aria-label="Open the Agent pane" data-tip="Agent"
              data-tip-detail="Click to open the Agent pane · drag to move the tab">
        <span class="agent-edge-tab-label" aria-hidden="true">Agent</span>
        <svg class="osprey-ic" data-icon="agent" aria-hidden="true"></svg>
        <span class="osprey-nav-badge" data-agent-badge hidden></span>
      </button>
    </div>`;

const tab = () => byId('agent-edge-tab');
const badge = () => qs(tab(), '[data-agent-badge]');
const position = () => tab().style.getPropertyValue('--agent-tab-y');
const stored = () => window.localStorage.getItem('osprey-agent-edge-tab');

/** @param {Partial<DOMRect>} box @returns {DOMRect} */
const rect = (box) =>
  /** @type {DOMRect} */ ({ left: 0, top: 0, width: 0, height: 0, right: 0, bottom: 0, ...box });

/** The workspace spans clientY 100 to 500. */
function stubWorkspace() {
  vi.spyOn(byId('workspace'), 'getBoundingClientRect').mockReturnValue(
    rect({ top: 100, height: 400, bottom: 500, width: 800, right: 800 })
  );
}

/** @param {string} type @param {number} clientY */
function pointer(type, clientY) {
  tab().dispatchEvent(new PointerEvent(type, { bubbles: true, button: 0, pointerId: 1, clientY }));
}

/**
 * Press at `from`, move through `path`, release, and click as the browser does.
 * @param {number} from @param {...number} path
 */
function drag(from, ...path) {
  pointer('pointerdown', from);
  for (const y of path) pointer('pointermove', y);
  pointer('pointerup', path.at(-1) ?? from);
  tab().click();
}

const open = vi.fn();

async function boot() {
  vi.resetModules();
  chatEvents = await import(`${JS}/chat-events.js`);
  edgeTab = await import(`${JS}/agent-edge-tab.js`);
  document.body.innerHTML = PAGE_HTML;
  return edgeTab.initAgentEdgeTab({ open });
}

beforeEach(() => {
  open.mockReset();
  window.localStorage.clear();
});

afterEach(() => {
  vi.restoreAllMocks();
  document.body.innerHTML = '';
});

test('a page without the tab wires nothing', async () => {
  vi.resetModules();
  const { initAgentEdgeTab } = await import(`${JS}/agent-edge-tab.js`);
  expect(initAgentEdgeTab({ open })).toBeNull();
});

describe('opening', () => {
  test('a click opens the Agent pane', async () => {
    await boot();
    tab().click();
    expect(open).toHaveBeenCalledTimes(1);
  });

  test('a press that moves less than the threshold is still a click', async () => {
    await boot();
    stubWorkspace();
    drag(300, 302);
    expect(open).toHaveBeenCalledTimes(1);
    expect(stored()).toBeNull();
  });
});

describe('moving along the edge', () => {
  test('starts in the middle', async () => {
    await boot();
    expect(position()).toBe('0.5');
  });

  test('a drag moves the tab, keeps where it was let go, and does not open the pane', async () => {
    await boot();
    stubWorkspace();
    drag(300, 250, 200);
    expect(position()).toBe('0.25');
    expect(stored()).toBe('0.25');
    expect(open).not.toHaveBeenCalled();
    expect(tab().hasAttribute('data-dragging')).toBe(false);
  });

  test('the click after a drag is the only one swallowed', async () => {
    await boot();
    stubWorkspace();
    drag(300, 200);
    await new Promise((resolve) => setTimeout(resolve, 0));
    tab().click();
    expect(open).toHaveBeenCalledTimes(1);
  });

  test('a drag past the workspace stops at its edge', async () => {
    await boot();
    stubWorkspace();
    drag(300, 900);
    expect(position()).toBe('1');
  });

  test('a cancelled drag keeps the position it reached and opens nothing', async () => {
    await boot();
    stubWorkspace();
    pointer('pointerdown', 300);
    pointer('pointermove', 400);
    pointer('pointercancel', 400);
    expect(position()).toBe('0.75');
    expect(stored()).toBe('0.75');
    expect(open).not.toHaveBeenCalled();
  });

  test('the stored position is where the next page puts it', async () => {
    window.localStorage.setItem('osprey-agent-edge-tab', '0.8');
    await boot();
    expect(position()).toBe('0.8');
  });

  test('a stored value that is not a number is ignored', async () => {
    window.localStorage.setItem('osprey-agent-edge-tab', 'top');
    await boot();
    expect(position()).toBe('0.5');
  });

  test('ArrowUp and ArrowDown move it and keep the place', async () => {
    await boot();
    const key = (/** @type {string} */ k) => {
      const event = new KeyboardEvent('keydown', { key: k, bubbles: true, cancelable: true });
      tab().dispatchEvent(event);
      return event;
    };
    expect(key('ArrowDown').defaultPrevented).toBe(true);
    expect(Number(position())).toBeCloseTo(0.55);
    key('ArrowUp');
    key('ArrowUp');
    expect(Number(position())).toBeCloseTo(0.45);
    expect(Number(stored())).toBeCloseTo(0.45);
    expect(key('Enter').defaultPrevented).toBe(false);
  });
});

describe('the waiting badge', () => {
  test('shows how many cards wait, and says so to a screen reader', async () => {
    await boot();
    expect(badge().hidden).toBe(true);

    chatEvents.emitChat('attention', { waiting: 2 });
    expect(badge().hidden).toBe(false);
    expect(badge().textContent).toBe('2');
    expect(tab().dataset.tipDetail).toBe(
      '2 waiting · Click to open the Agent pane · drag to move the tab'
    );
    expect(tab().getAttribute('aria-description')).toBe('2 cards wait on you');

    chatEvents.emitChat('attention', { waiting: 1 });
    expect(badge().textContent).toBe('1');
    expect(tab().getAttribute('aria-description')).toBe('1 card waits on you');
  });

  test('nothing waiting takes the badge and the description down', async () => {
    await boot();
    chatEvents.emitChat('attention', { waiting: 3 });
    chatEvents.emitChat('attention', { waiting: 0 });

    expect(badge().hidden).toBe(true);
    expect(badge().textContent).toBe('');
    expect(tab().dataset.tipDetail).toBe('Click to open the Agent pane · drag to move the tab');
    expect(tab().hasAttribute('aria-description')).toBe(false);
  });
});

describe('minimizeIntoEdgeTab', () => {
  const PANE = rect({ left: 500, top: 0, width: 300, height: 600, right: 800, bottom: 600 });

  /** @param {boolean} reduce */
  function motion(reduce) {
    vi.spyOn(window, 'matchMedia').mockReturnValue(
      /** @type {MediaQueryList} */ (/** @type {unknown} */ ({ matches: reduce }))
    );
  }

  /** @returns {{ finish: () => void, keyframes: any[] }} */
  function stubAnimate() {
    /** @type {{ onfinish: (() => void) | null, oncancel: (() => void) | null }} */
    const animation = { onfinish: null, oncancel: null };
    const record = { keyframes: /** @type {any[]} */ ([]), finish: () => animation.onfinish?.() };
    HTMLElement.prototype.animate = /** @type {any} */ (
      vi.fn((keyframes) => {
        record.keyframes = keyframes;
        return animation;
      })
    );
    return record;
  }

  afterEach(() => {
    // jsdom has no Web Animations; the stub must not leak into other tests.
    delete (/** @type {any} */ (HTMLElement.prototype).animate);
  });

  test('an outline of the pane shrinks onto the tab, then goes', async () => {
    await boot();
    motion(false);
    vi.spyOn(tab(), 'getBoundingClientRect').mockReturnValue(
      rect({ left: 780, top: 280, width: 20, height: 30 })
    );
    const run = stubAnimate();

    edgeTab.minimizeIntoEdgeTab(PANE);

    const ghost = qs(document, '.agent-edge-tab-ghost');
    expect(ghost.getAttribute('aria-hidden')).toBe('true');
    expect(ghost.style.left).toBe('500px');
    expect(ghost.style.height).toBe('600px');
    // From the pane's corner (500, 0) to the tab's (780, 280), 20/300 wide, 30/600 high.
    expect(run.keyframes.at(-1).transform).toBe(
      `translate(280px, 280px) scale(${20 / 300}, ${30 / 600})`
    );
    run.finish();
    expect(document.querySelector('.agent-edge-tab-ghost')).toBeNull();
  });

  test('nothing moves for a viewer who asked for no motion', async () => {
    await boot();
    motion(true);
    vi.spyOn(tab(), 'getBoundingClientRect').mockReturnValue(
      rect({ left: 780, top: 280, width: 20, height: 30 })
    );
    const run = stubAnimate();
    edgeTab.minimizeIntoEdgeTab(PANE);
    expect(document.querySelector('.agent-edge-tab-ghost')).toBeNull();
    expect(run.keyframes).toEqual([]);
  });

  test('nothing moves without a pane box or while the tab is not drawn', async () => {
    await boot();
    motion(false);
    stubAnimate();
    edgeTab.minimizeIntoEdgeTab(null);
    // jsdom draws nothing: the tab's box is empty, as it is while hidden.
    edgeTab.minimizeIntoEdgeTab(PANE);
    expect(document.querySelector('.agent-edge-tab-ghost')).toBeNull();
  });
});
