import { describe, expect, it, vi } from 'vitest';
import { metaLine, proposalElement, refresh, safeLink } from '../panel/panel.js';

/** A document with just enough of the DOM for the panel's own code. */
function fakeDocument() {
  /** @type {Record<string, any>} */
  const parts = {};
  for (const name of ['status', 'list']) {
    parts[name] = {
      textContent: '',
      children: /** @type {any[]} */ ([]),
      classes: new Set(),
      classList: {
        add: (/** @type {string} */ c) => parts[name].classes.add(c),
        remove: (/** @type {string} */ c) => parts[name].classes.delete(c),
      },
      replaceChildren: (/** @type {any[]} */ ...kids) => {
        parts[name].children = kids;
      },
    };
  }
  const doc = {
    parts,
    createElement: (/** @type {string} */ tag) => ({
      tag,
      children: /** @type {any[]} */ ([]),
      append(/** @type {any[]} */ ...kids) {
        this.children.push(...kids);
      },
    }),
    querySelector: (/** @type {string} */ selector) =>
      parts[selector.replace('[data-part="', '').replace('"]', '')] ?? null,
  };
  return /** @type {any} */ (doc);
}

const PROPOSAL = {
  title: 'Panel rf/rf-overview: RF overview',
  web_url: 'https://git.example/mr/7',
  branch: 'panels/ada/rf-overview',
  author: 'ada',
  created_at: '2026-12-01T10:00:00Z',
};

describe('safeLink', () => {
  it('links http and https addresses only', () => {
    expect(safeLink('https://git.example/mr/7')).toBe('https://git.example/mr/7');
    expect(safeLink('http://git.example/mr/7')).toBe('http://git.example/mr/7');
    expect(safeLink('javascript:alert(1)')).toBeNull();
    expect(safeLink('/relative')).toBeNull();
    expect(safeLink(null)).toBeNull();
  });
});

describe('metaLine', () => {
  it('says who proposed it, when and on which branch', () => {
    expect(metaLine(PROPOSAL)).toBe('proposed by ada · 2026-12-01 · panels/ada/rf-overview');
  });
  it('leaves out what the forge did not say', () => {
    expect(metaLine({ ...PROPOSAL, author: null, created_at: null })).toBe(PROPOSAL.branch);
  });
});

describe('proposalElement', () => {
  it('writes the title as text and links the request in a new tab', () => {
    const item = proposalElement(fakeDocument(), { ...PROPOSAL, title: '<img onerror=x>' });
    const [title, meta] = /** @type {any} */ (item).children;
    expect(title.tag).toBe('a');
    expect(title.textContent).toBe('<img onerror=x>');
    expect(title.innerHTML).toBeUndefined();
    expect(title.href).toBe(PROPOSAL.web_url);
    expect(title.rel).toBe('noopener noreferrer');
    expect(meta.textContent).toContain('proposed by ada');
  });
  it('does not link an address that is not http', () => {
    const item = proposalElement(fakeDocument(), { ...PROPOSAL, web_url: 'javascript:x' });
    expect(/** @type {any} */ (item).children[0].tag).toBe('span');
  });
});

describe('refresh', () => {
  it('draws the open proposals and counts them', async () => {
    const doc = fakeDocument();
    const fetcher = vi.fn(async () => ({
      ok: true,
      json: async () => ({
        proposals: [PROPOSAL],
        target: 'web/canopy/library/screens/panels',
        base_branch: 'main',
      }),
    }));
    await refresh(doc, /** @type {any} */ (fetcher));
    expect(fetcher).toHaveBeenCalledWith('api/proposals');
    expect(doc.parts.list.children).toHaveLength(1);
    expect(doc.parts.status.textContent).toBe(
      '1 waiting for review, into web/canopy/library/screens/panels on main.'
    );
  });
  it('says so when nothing is waiting', async () => {
    const doc = fakeDocument();
    const fetcher = async () => ({ ok: true, json: async () => ({ proposals: [] }) });
    await refresh(doc, /** @type {any} */ (fetcher));
    expect(doc.parts.status.textContent).toBe('No proposal is waiting for review.');
  });
  it('shows the backend’s reason when the list cannot be read', async () => {
    const doc = fakeDocument();
    const fetcher = async () => ({
      ok: false,
      status: 503,
      json: async () => ({ detail: 'proposing a panel is not set up' }),
    });
    await refresh(doc, /** @type {any} */ (fetcher));
    expect(doc.parts.list.children).toHaveLength(0);
    expect(doc.parts.status.textContent).toContain('not set up');
    expect(doc.parts.status.classes.has('proposals-error')).toBe(true);
  });
});
