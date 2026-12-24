import { beforeEach, describe, expect, it, vi } from 'vitest';
import {
  charts,
  metaLine,
  panelOf,
  query,
  refresh,
  showResult,
  showState,
} from '../panel/panel.js';

// The panel's markup, as index.html carries it.
const MARKUP = `
  <select data-field="model" hidden></select>
  <select data-field="energy" hidden></select>
  <span data-field="analyses"></span>
  <span data-field="status" hidden></span>
  <p data-field="error" hidden></p>
  <p data-field="meta" hidden></p>
  <div data-field="body"></div>`;

/** @param {string} name @param {number[]} [energies] */
function model(name, energies = []) {
  return {
    name,
    label: name.toUpperCase(),
    engine: 'pyat',
    engine_settings: { bend_pass: 'ExactSectorBendPass' },
    deck: `${name}.lte`,
    energies_gev: energies,
    analyses: ['optics', 'da'],
  };
}

/** @param {'ready' | 'queued' | 'running' | 'failed' | 'absent' | 'unavailable'} status @param {object} [over] */
function entry(status, over = {}) {
  return { status, key: 'k1', settings: { nturns: 128 }, deadline_s: 300, ...over };
}

/** @param {object} [over] */
function state(over = {}) {
  return {
    error: null,
    models: [model('sr'), model('booster', [0.425, 6])],
    analyses: [
      { name: 'optics', label: 'Optics' },
      { name: 'chromaticity', label: 'Chromaticity' },
      { name: 'da', label: 'Dynamic aperture' },
    ],
    selected: { model: 'sr', energy_gev: null },
    results: {
      optics: entry('ready', { scalars: { tune_x: 14.13 } }),
      da: entry('absent', { key: 'k2' }),
    },
    ...over,
  };
}

/**
 * An entry of a simulated model: no key, no deadline.
 * @param {'ready' | 'unavailable'} status @param {object} [over]
 */
function servedEntry(status, over = {}) {
  return { status, settings: {}, ...over };
}

/** A single-pass model the simulator serves: no deck, no energies. */
function servedModel() {
  return {
    name: 'bts',
    label: 'bts',
    engine: 'pyorbit',
    engine_settings: {},
    deck: null,
    served: true,
    energies_gev: [],
    analyses: ['beam_profile', 'bpm_readings'],
  };
}

/** The state of a simulated model; its entries carry no key and no read_at. */
function servedState(over = {}) {
  return {
    error: null,
    models: [servedModel(), model('sr')],
    analyses: [
      { name: 'optics', label: 'Optics' },
      { name: 'beam_profile', label: 'Beam profile' },
      { name: 'bpm_readings', label: 'BPM readings' },
    ],
    selected: { model: 'bts', energy_gev: null },
    results: {
      beam_profile: servedEntry('ready'),
      bpm_readings: servedEntry('ready'),
    },
    ...over,
  };
}

const READ_AT = '2026-12-08T10:00:00Z';

const PROFILE = {
  ...servedEntry('ready'),
  scalars: {},
  units: {},
  read_at: READ_AT,
  model: 'bts',
  analysis: 'beam_profile',
  tables: {
    profile: {
      columns: {
        s: [0, 1, 2, 3],
        energy_mev: [100, 100.5, 101, 101.5],
        size_x_m: [1e-3, 1.2e-3, 1.1e-3, 1e-3],
        size_y_m: [2e-3, 1.8e-3, 1.9e-3, 2e-3],
        size_z_m: [3e-3, 3e-3, 3.1e-3, 3.2e-3],
      },
    },
  },
};

/** @param {(number | null)[]} phase */
function bpms(phase) {
  return {
    ...servedEntry('ready'),
    scalars: {},
    units: {},
    read_at: READ_AT,
    model: 'bts',
    analysis: 'bpm_readings',
    tables: {
      bpms: {
        columns: {
          s: [1, 2, 3, 4, 5],
          bpm: ['BPM1', 'BPM2', 'BPM3', 'BPM4', 'BPM5'],
          x_m: [1e-4, -2e-4, 0, 3e-4, 1e-4],
          y_m: [0, 1e-4, 2e-4, -1e-4, 0],
          phase_advance_deg: phase,
        },
      },
    },
  };
}

const OPTICS = {
  ...entry('ready', {
    scalars: { tune_x: 14.13, tune_y: 6.22, circumference_m: 234.1 },
    units: { circumference_m: 'm' },
  }),
  model: 'sr',
  analysis: 'optics',
  tables: {
    twiss: { columns: { s: [0, 1, 2], beta_x: [1, 2, 1], beta_y: [2, 1, 2], eta_x: [0, 0.1, 0] } },
  },
};

/** @param {unknown} body @param {number} [status] */
function answer(body, status = 200) {
  return { ok: status < 400, status, statusText: 'x', json: async () => body };
}

/** @type {ReturnType<typeof panelOf>} */
let panel;

beforeEach(() => {
  localStorage.clear();
  document.body.innerHTML = MARKUP;
  panel = panelOf(document.body);
});

describe('showState', () => {
  it('offers the models and the analyses the selected one runs', () => {
    showState(panel, state());
    expect(panel.model.hidden).toBe(false);
    expect([...panel.model.options].map((o) => o.textContent)).toEqual(['SR', 'BOOSTER']);
    const buttons = [...panel.analyses.querySelectorAll('button')];
    expect(buttons.map((b) => b.dataset.analysis)).toEqual(['optics', 'da']);
    expect(buttons.map((b) => b.getAttribute('aria-pressed'))).toEqual(['true', 'false']);
    expect(buttons[1].dataset.status).toBe('absent');
  });

  it('hides the energy picker for a model with one energy and shows it for a ramped one', () => {
    showState(panel, state());
    expect(panel.energy.hidden).toBe(true);
    showState(panel, state({ selected: { model: 'booster', energy_gev: 6 } }));
    expect(panel.energy.hidden).toBe(false);
    expect(panel.energy.value).toBe('6');
    expect(panel.choice).toMatchObject({ model: 'booster', energy: 6 });
  });

  it('says what stands behind the numbers', () => {
    showState(panel, state());
    expect(panel.status.textContent).toBe('ready');
    expect(panel.status.className).toContain('osprey-chip--ok');
    expect(panel.meta.textContent).toBe(
      'engine pyat · deck sr.lte · bend_pass ExactSectorBendPass · nturns 128'
    );
  });

  it('shows the backend error and nothing else when no model is offered', () => {
    showState(
      panel,
      state({ error: 'no lattice model is configured', models: [], selected: null, results: {} })
    );
    expect(panel.error.hidden).toBe(false);
    expect(panel.error.textContent).toBe('no lattice model is configured');
    expect(panel.analyses.children).toHaveLength(0);
  });

  it('leaves an unchanged select alone, so a poll does not close it', () => {
    showState(panel, state());
    const option = panel.model.options[0];
    showState(panel, state());
    expect(panel.model.options[0]).toBe(option);
  });
});

describe('showResult', () => {
  it('draws the charts, the scalars and both file links of a ready result', () => {
    panel.choice = { model: 'sr', energy: null, analysis: 'optics' };
    showResult(panel, OPTICS);
    expect(panel.body.querySelectorAll('svg')).toHaveLength(3);
    expect(panel.body.textContent).toContain('circumference_m234.1 m');
    const links = [...panel.body.querySelectorAll('a')].map((a) => a.getAttribute('href'));
    expect(links).toEqual([
      'api/export?model=sr&analysis=optics&format=csv',
      'api/export?model=sr&analysis=optics&format=sdds',
    ]);
  });

  it('shows a failure with its reason and a retry', () => {
    showResult(panel, {
      ...entry('failed', { error: 'stopped at its deadline of 300 s' }),
      model: 'sr',
      analysis: 'da',
    });
    expect(panel.body.textContent).toContain('stopped at its deadline of 300 s');
    expect(panel.body.querySelector('[data-action="retry"]')).not.toBeNull();
  });

  it('says a running analysis is shared and bounded', () => {
    showResult(panel, { ...entry('running', { elapsed_s: 41.6 }), model: 'sr', analysis: 'da' });
    expect(panel.body.textContent).toContain('da: computing for 42 s');
    expect(panel.body.textContent).toContain('deadline 300 s');
  });
});

describe('charts', () => {
  it('draws a footprint as a tune diagram and an amplitude map', () => {
    const result = {
      ...entry('ready'),
      model: 'sr',
      analysis: 'footprint',
      tables: {
        tunes: {
          columns: {
            x_mm: [1, 2],
            y_mm: [1, 1],
            tune_x: [0.13, 0.131],
            tune_y: [0.22, 0.221],
            diffusion: [-8, -3],
          },
        },
      },
    };
    const drawn = charts('footprint', result);
    expect(drawn).toHaveLength(2);
    expect(drawn[0]).toContain('class="lt-res"');
  });

  it('draws nothing for a result without the table', () => {
    expect(charts('lma', { ...entry('ready'), model: 'sr', analysis: 'lma', tables: {} })).toEqual(
      []
    );
  });
});

describe('single-pass charts', () => {
  it('draws a beam profile as energy and envelope against s', () => {
    const drawn = charts('beam_profile', PROFILE);
    expect(drawn).toHaveLength(2);
    expect(drawn[0]).toContain('aria-label="E [MeV] against s [m]"');
    expect(drawn[1]).toContain('against s [m]');
    for (const label of ['σx', 'σy', 'σz']) expect(drawn[1]).toContain(`>${label}</text>`);
    expect(drawn[1].match(/<path class="lt-line"/g)).toHaveLength(3);
  });

  it('draws BPM readings as orbit and phase advance against s', () => {
    const drawn = charts('bpm_readings', bpms([null, 40, 42, 41, 39]));
    expect(drawn).toHaveLength(2);
    expect(drawn[0]).toContain('against s [m]');
    expect(drawn[0]).toContain('>x</text>');
    expect(drawn[0]).toContain('>y</text>');
    expect(drawn[1]).toContain('aria-label="Δφ [deg] against s [m]"');
  });

  it('breaks the phase advance at a missing value instead of drawing it as zero', () => {
    for (const missing of [null, NaN]) {
      const drawn = charts('bpm_readings', bpms([30, 40, missing, 41, 39]))[1];
      // The line splits in two around the gap, and only the four served values are points.
      expect(drawn.match(/<path class="lt-line"/g)).toHaveLength(2);
      expect(drawn.match(/<circle class="lt-pt"/g)).toHaveLength(4);
    }
  });

  it('draws an empty phase-advance chart when no BPM serves a phase advance', () => {
    const drawn = charts('bpm_readings', bpms([null, null, null, null, null]));
    expect(drawn).toHaveLength(2);
    expect(drawn[1]).not.toContain('class="lt-line"');
    expect(drawn[1]).not.toContain('class="lt-pt"');
    expect(drawn[0].match(/<path class="lt-line"/g)).toHaveLength(2);
  });

  it('draws nothing for a single-pass result without its table', () => {
    expect(charts('beam_profile', { ...PROFILE, tables: {} })).toEqual([]);
    expect(charts('bpm_readings', { ...bpms([]), tables: {} })).toEqual([]);
  });

  it('leaves the optics charts of a ring as they are', () => {
    const drawn = charts('optics', OPTICS);
    expect(drawn).toHaveLength(3);
    expect(drawn[0]).toContain('aria-label="β [m] against s [m]"');
    expect(drawn[1]).toContain('aria-label="ηx [m] against s [m]"');
    expect(drawn[2]).toContain('class="lt-res"');
  });
});

describe('a simulated model', () => {
  it('hides the energy picker and says the values are served, single pass', () => {
    showState(panel, servedState());
    expect(panel.energy.hidden).toBe(true);
    expect(panel.choice).toMatchObject({ model: 'bts', energy: null, analysis: 'beam_profile' });
    expect(panel.meta.textContent).toBe('single pass · served values');
    expect(panel.meta.textContent).not.toContain('deck');
  });

  it('names the read time of the result it shows', () => {
    showState(panel, servedState());
    showResult(panel, PROFILE);
    expect(panel.meta.textContent).toBe(`single pass · served values at ${READ_AT}`);
    expect(panel.body.querySelectorAll('svg')).toHaveLength(2);
    // A poll keeps the read time of the result still on screen.
    showState(panel, servedState());
    expect(panel.meta.textContent).toBe(`single pass · served values at ${READ_AT}`);
  });

  it('gives an unavailable analysis its own chip', () => {
    const reason = 'the simulator does not serve bts on this target';
    showState(
      panel,
      servedState({
        results: {
          beam_profile: servedEntry('unavailable', { reason }),
          bpm_readings: servedEntry('ready'),
        },
      })
    );
    expect(panel.status.textContent).toBe('unavailable');
    expect(panel.status.className).toContain('osprey-chip--warn');
    expect(panel.analyses.querySelector('button')?.dataset.status).toBe('unavailable');
  });

  it('shows why an analysis is unavailable, never that it is computing', () => {
    const reason = 'the simulator does not serve bts on this target';
    showResult(panel, {
      ...servedEntry('unavailable', { reason }),
      model: 'bts',
      analysis: 'beam_profile',
    });
    expect(panel.body.textContent).toContain('beam_profile unavailable');
    expect(panel.body.querySelector('.lt-reason')?.textContent).toBe(reason);
    expect(panel.body.textContent).not.toContain('computing');
    expect(panel.body.textContent).not.toContain('deadline');
    expect(panel.body.querySelector('[data-action="retry"]')).toBeNull();
  });

  it('draws an unavailable analysis from the state without asking for its result', async () => {
    const reason = 'no answer from the simulator within 4 s';
    const fetchMock = vi.fn(async () =>
      answer(
        servedState({
          results: { beam_profile: servedEntry('unavailable', { reason }) },
        })
      )
    );
    vi.stubGlobal('fetch', fetchMock);
    await refresh(panel);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(panel.body.textContent).toContain(reason);
  });

  it('reads a ready served result through the result route without an energy', async () => {
    const fetchMock = vi.fn(async (/** @type {string} */ url) =>
      answer(url.startsWith('api/state') ? servedState() : PROFILE)
    );
    vi.stubGlobal('fetch', fetchMock);
    await refresh(panel);
    expect(fetchMock.mock.calls[1][0]).toBe('api/result?model=bts&analysis=beam_profile');
    expect(panel.body.querySelectorAll('svg')).toHaveLength(2);
    expect(panel.meta.textContent).toBe(`single pass · served values at ${READ_AT}`);
  });
});

describe('query and metaLine', () => {
  it('names the choice', () => {
    expect(query({ model: 'booster', energy: 6, analysis: 'da' })).toBe(
      'model=booster&energy_gev=6&analysis=da'
    );
    expect(query({ model: null, energy: null, analysis: null })).toBe('');
  });

  it('adds when a ready result was computed', () => {
    const line = metaLine(
      model('sr'),
      entry('ready', { computed_at: '2026-11-10T10:00:00Z', elapsed_s: 12.5 })
    );
    expect(line).toContain('computed 2026-11-10T10:00:00Z in 12.5 s');
  });
});

describe('refresh', () => {
  it('reads the state, then the ready result once', async () => {
    const fetchMock = vi.fn(async (/** @type {string} */ url) =>
      answer(url.startsWith('api/state') ? state() : OPTICS)
    );
    vi.stubGlobal('fetch', fetchMock);
    await refresh(panel);
    await refresh(panel);
    const urls = fetchMock.mock.calls.map(([url]) => url);
    expect(urls).toEqual([
      'api/state?',
      'api/result?model=sr&analysis=optics',
      'api/state?model=sr',
    ]);
    expect(panel.body.querySelectorAll('svg')).toHaveLength(3);
  });

  it('asks for an absent analysis once and then follows it through the state', async () => {
    panel.choice.analysis = 'da';
    const running = state({ results: { da: entry('running', { key: 'k2', elapsed_s: 3 }) } });
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(answer(state()))
      .mockResolvedValueOnce(
        answer({ ...entry('queued', { key: 'k2' }), model: 'sr', analysis: 'da' })
      )
      .mockResolvedValueOnce(answer(running));
    vi.stubGlobal('fetch', fetchMock);
    await refresh(panel);
    expect(panel.body.textContent).toContain('queued');
    await refresh(panel);
    expect(fetchMock).toHaveBeenCalledTimes(3);
    expect(panel.body.textContent).toContain('computing for 3 s');
  });

  it('retries a failed analysis through the result route', async () => {
    panel.choice.analysis = 'da';
    const failed = state({ results: { da: entry('failed', { key: 'k2', error: 'boom' }) } });
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(answer(failed))
      .mockResolvedValueOnce(
        answer({ ...entry('queued', { key: 'k2' }), model: 'sr', analysis: 'da' })
      );
    vi.stubGlobal('fetch', fetchMock);
    await refresh(panel, { retry: true });
    expect(fetchMock.mock.calls[1][0]).toBe('api/result?model=sr&analysis=da&retry=true');
  });

  it('drops a stored choice the deployment no longer offers', async () => {
    panel.choice = { model: 'gone', energy: 3, analysis: 'optics' };
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => answer({ detail: 'there is no model gone' }, 404))
    );
    await refresh(panel);
    expect(panel.choice).toEqual({ model: null, energy: null, analysis: 'optics' });
  });

  it('says so when the backend does not answer', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => Promise.reject(new Error('offline')))
    );
    await refresh(panel);
    expect(panel.error.textContent).toBe('The lattice backend is not answering: offline');
  });
});
