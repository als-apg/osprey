// @ts-check
/**
 * Unit tests for the loading bar and the loading state
 * (design_system/static/js/loading.js, `.osprey-loading*` in primitives.css):
 *   npx vitest run tests/interfaces/design_system/loading.test.mjs
 *
 * The builders, and the one definition behind them: the bar's look, sweep
 * and reduced-motion rule live in primitives.css alone, and the web
 * terminal's start-up screen, which must draw before any module arrives,
 * writes the same markup by hand with the same mark.
 */

import { readFileSync } from 'node:fs';
import { join } from 'node:path';

import { test, expect, describe } from 'vitest';

import {
  LOADING_MARK_PATH,
  loadingBar,
  loadingState,
  setLoadingProgress,
} from '/design-system/js/loading.js';

/** @param {string} relative a path under src/osprey/interfaces */
const source = (relative) =>
  readFileSync(join(import.meta.dirname, '../../../src/osprey/interfaces', relative), 'utf8');

describe('loadingBar', () => {
  test('a bar beside text is decoration: no role, hidden from the tree', () => {
    const bar = loadingBar();
    expect(bar.className).toBe('osprey-loading-bar');
    expect(bar.getAttribute('aria-hidden')).toBe('true');
    expect(bar.hasAttribute('role')).toBe(false);
    expect(bar.hasAttribute('data-progress')).toBe(false);
  });

  test('a labelled bar is a progressbar with no value while it sweeps', () => {
    const bar = loadingBar({ label: 'Loading workspace' });
    expect(bar.getAttribute('role')).toBe('progressbar');
    expect(bar.getAttribute('aria-label')).toBe('Loading workspace');
    expect(bar.getAttribute('aria-valuemin')).toBe('0');
    expect(bar.getAttribute('aria-valuemax')).toBe('100');
    expect(bar.hasAttribute('aria-valuenow')).toBe(false);
  });

  test('edge is the full-width variant', () => {
    expect(loadingBar({ edge: true }).className).toBe(
      'osprey-loading-bar osprey-loading-bar--edge'
    );
  });
});

describe('setLoadingProgress', () => {
  test('a value makes the bar a filling one, clamped to 0..1', () => {
    const bar = loadingBar({ label: 'Loading' });
    setLoadingProgress(bar, 0.5);
    expect(bar.hasAttribute('data-progress')).toBe(true);
    expect(bar.style.getPropertyValue('--osprey-loading-progress')).toBe('0.500');
    expect(bar.getAttribute('aria-valuenow')).toBe('50');
    setLoadingProgress(bar, 7);
    expect(bar.style.getPropertyValue('--osprey-loading-progress')).toBe('1.000');
    expect(bar.getAttribute('aria-valuenow')).toBe('100');
    setLoadingProgress(bar, -1);
    expect(bar.getAttribute('aria-valuenow')).toBe('0');
  });

  test('null returns it to the sweep', () => {
    const bar = loadingBar({ label: 'Loading' });
    setLoadingProgress(bar, 0.5);
    setLoadingProgress(bar, null);
    expect(bar.hasAttribute('data-progress')).toBe(false);
    expect(bar.hasAttribute('aria-valuenow')).toBe(false);
    expect(bar.style.getPropertyValue('--osprey-loading-progress')).toBe('');
  });

  test('a decorative bar gets no value to announce', () => {
    const bar = loadingBar();
    setLoadingProgress(bar, 0.25);
    expect(bar.hasAttribute('data-progress')).toBe(true);
    expect(bar.hasAttribute('aria-valuenow')).toBe(false);
  });
});

describe('loadingState', () => {
  test('is the mark, one line of text and a bar', () => {
    const root = loadingState({ text: 'Loading runs' });
    expect(root.className).toBe('osprey-loading');
    expect([...root.children].map((c) => c.getAttribute('class'))).toEqual([
      'osprey-loading-mark',
      'osprey-loading-text',
      'osprey-loading-bar',
    ]);
    expect(root.querySelector('.osprey-loading-text')?.textContent).toBe('Loading runs');
    const mark = /** @type {Element} */ (root.querySelector('.osprey-loading-mark'));
    expect(mark.getAttribute('aria-hidden')).toBe('true');
    expect(mark.querySelector('path')?.getAttribute('d')).toBe(LOADING_MARK_PATH);
  });

  test('compact, and without a bar', () => {
    const root = loadingState({ text: 'Loading', bar: false, compact: true });
    expect(root.className).toBe('osprey-loading osprey-loading--compact');
    expect(root.querySelector('.osprey-loading-bar')).toBeNull();
  });
});

describe('one definition', () => {
  const primitives = source('design_system/static/css/primitives.css');
  const terminal = source('web_terminal/static/css/terminal.css');
  const shell = source('web_terminal/static/index.html');

  test('primitives.css defines the bar: height, colours, sweep, reduced motion', () => {
    const rule = /\.osprey-loading-bar \{([^}]*)\}/.exec(primitives)?.[1] ?? '';
    expect(rule).toContain('height: 2px');
    expect(rule).toContain('background: var(--surface-hairline)');
    const sweep = /\.osprey-loading-bar::after \{([^}]*)\}/.exec(primitives)?.[1] ?? '';
    expect(sweep).toContain('background: var(--color-accent)');
    expect(sweep).toContain(
      'animation: osprey-loading-sweep calc(var(--duration-slow) * 4) ease-in-out infinite'
    );
    expect(primitives).toContain('@keyframes osprey-loading-sweep');
    expect(primitives).toContain('scaleX(var(--osprey-loading-progress, 0))');
    const reduced = primitives.slice(primitives.indexOf('.osprey-loading-detail[hidden]'));
    expect(
      /@media \(prefers-reduced-motion: reduce\) \{\s*\.osprey-loading-bar::after \{[^}]*animation: none;/.test(
        reduced
      )
    ).toBe(true);
  });

  test('the web terminal draws no bar of its own', () => {
    expect(terminal).not.toContain('@keyframes boot-veil-sweep');
    expect(terminal).not.toMatch(/\.boot-veil-(bar|mark|status|detail)/);
    expect(terminal).not.toContain('--boot-progress');
    // The tile's bar is the primitive, placed; it sets no look of its own.
    const tileBar = /\.tile-loading-bar \{([^}]*)\}/.exec(terminal)?.[1] ?? '';
    expect(tileBar).not.toMatch(/height|background|animation/);
  });

  test("the start-up screen is the primitive's markup, with the helper's mark", () => {
    const veil =
      /<div class="boot-veil osprey-loading" id="boot-veil"[\s\S]*?<\/div>\s*<\/div>/.exec(
        shell
      )?.[0];
    expect(veil).toBeTruthy();
    const doc = new DOMParser().parseFromString(/** @type {string} */ (veil), 'text/html');
    const root = /** @type {HTMLElement} */ (doc.getElementById('boot-veil'));
    expect(root.getAttribute('role')).toBe('status');
    expect(root.getAttribute('aria-live')).toBe('polite');
    expect(
      [...root.children].map((c) => [c.getAttribute('class'), c.hasAttribute('hidden')])
    ).toEqual([
      ['osprey-loading-mark', false],
      ['osprey-loading-text', false],
      ['osprey-loading-bar', false],
      ['osprey-loading-detail', true],
      ['osprey-btn sm', true],
    ]);
    expect(root.querySelector('.osprey-loading-mark path')?.getAttribute('d')).toBe(
      LOADING_MARK_PATH
    );
    expect(root.querySelector('[data-boot-status]')?.textContent).toBe('Loading workspace');
    const bar = /** @type {Element} */ (root.querySelector('[data-boot-bar]'));
    expect(bar.className).toBe('osprey-loading-bar');
    expect(bar.getAttribute('role')).toBe('progressbar');
    expect(bar.getAttribute('aria-label')).toBe('Loading workspace');
    expect(bar.hasAttribute('data-progress')).toBe(false);
  });

  test('the start-up scripts fill the bar through the primitive property', () => {
    for (const file of ['shell-boot.js', 'shell-reveal.js']) {
      const text = source(`web_terminal/static/js/${file}`);
      expect(text).toContain("setProperty('--osprey-loading-progress'");
      expect(text).not.toContain('--boot-progress');
    }
  });
});
