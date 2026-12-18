/**
 * Where a Settings dialog opens: over the settings panel when the page has
 * one, over the page otherwise.
 */
import { afterEach, describe, expect, it } from 'vitest';

import { mountSettingsDialog } from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/dialog.js';

/** @returns {HTMLElement} a built dialog overlay */
function overlay() {
  const node = document.createElement('div');
  node.className = 'settings-review-overlay';
  return node;
}

afterEach(() => {
  document.body.replaceChildren();
});

describe('mountSettingsDialog', () => {
  it('opens the dialog inside the settings panel', () => {
    const panel = document.createElement('div');
    panel.id = 'settings-drawer';
    document.body.appendChild(panel);
    const node = overlay();

    mountSettingsDialog(node);

    expect(node.parentElement).toBe(panel);
  });

  it('covers the page when there is no settings panel', () => {
    const node = overlay();

    mountSettingsDialog(node);

    expect(node.parentElement).toBe(document.body);
  });
});
