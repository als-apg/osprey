---
name: lattice
description: >
  Read the lattice model results the Lattice panel shows: optics (Twiss
  functions, tunes, chromaticity), tune against momentum offset, dynamic
  aperture, tune footprint and local momentum aperture, per configured model
  and energy; for a single-pass model (a transfer line or linac the simulator
  serves) only the beam profile and BPM readings, with no energy, read fresh
  as the served state at read_at. lattice_state lists the models and what is computed,
  lattice_result returns one analysis's numbers, lattice_export returns them
  as a CSV or SDDS file. Use when asked for the "model tunes", the "design
  chromaticity", "beta functions", "dispersion", the "dynamic aperture",
  "momentum aperture", "tune footprint", the "beam profile", "beam size along
  the line", "BPM readings", "what does the lattice panel show",
  or to "export the twiss table". NOT for measured machine values, and not
  for changing the lattice: the app is read-only.
---

# Lattice

The agent and the Lattice panel read one backend. Each analysis is computed
once per deployment for a given deck, energy, engine and settings, and cached;
the number you read is the number every operator's panel shows. Nothing here
writes to the machine.

A single-pass model (`served: true`) is different: it has no deck to compute
from. Its two analyses, `beam_profile` and `bpm_readings`, are the state the
simulator serves, read fresh on every call and stamped with `read_at`; nothing
is cached, and the model has no energy, tunes or chromaticity.

## The tools

| Tool | Panel equivalent |
|---|---|
| `lattice_state(model?, energy_gev?)` | the model and energy pickers, the analysis toggle and its status |
| `lattice_result(analysis, model?, energy_gev?, wait_s?, retry?, max_rows?)` | the charts and the Results list of one analysis |
| `lattice_export(analysis, format?, model?, energy_gev?, table?)` | the CSV and SDDS buttons |

## Look first

Call `lattice_state`. It computes nothing and answers:

- `models`: each configured model with its `engine` (`pyat`, `elegant`, or a
  facility engine), `engine_settings`, `energies_gev` (empty when the model has
  one energy, and for a single-pass model, which has no energy), `served` and
  the `analyses` it offers. A `note` says why a single-pass model offers none.
- `selected`: the model and energy the rest of the answer is for (the first
  model and its first energy when you name none).
- `results`: per analysis its `settings`, `deadline_s` and `status`: `ready`
  (with `scalars`), `running`, `queued`, `failed` (with `error`) or `absent`.
  A single-pass model's analysis is `ready` or `unavailable` (with `reason`).

Scalars such as the tunes and chromaticities are already in `lattice_state`
for a ready analysis; you only need `lattice_result` for the tables.

## Read a result

`lattice_result` starts the analysis when it is absent and waits up to
`wait_s` (45 s at most per call). A status of `running` or `queued` is not an
error: say it is computing, and call again. Long analyses (dynamic aperture,
momentum aperture) can take minutes; `deadline_s` is the facility's bound.

- `failed`: report `error` as it stands. A deadline failure means the facility
  must raise `deadline_s` or reduce the analysis's settings in the
  deployment's configuration; do not retry it in a loop. Pass `retry=true`
  once, and only when the operator asks or the cause was fixed.
- `unavailable` (single-pass model only): the simulator does not serve it
  right now; report `reason` as it stands. Do not pass `energy_gev`: a
  single-pass model refuses one.
- Tables are thinned to `max_rows` evenly spaced rows (`rows_total` tells you
  when). Use `lattice_export` when every row matters.

| Analysis | Scalars | Table |
|---|---|---|
| `optics` | `tune_x/y`, `chromaticity_x/y` | `twiss`: `s`, `beta_x`, `beta_y`, `eta_x` |
| `chromaticity` | `chromaticity_x/y`, `chromaticity2_x/y`, `chromaticity3_x/y` | `tune_vs_dp`: `dp_pct`, `tune_x`, `tune_y` |
| `da` | `area_mm2` | `aperture`: `x_mm`, `y_mm` |
| `footprint` | particle counts | `tunes`: `x_mm`, `y_mm`, `tune_x`, `tune_y` |
| `lma` | smallest acceptance | `aperture`: `s`, `dp_plus_pct`, `dp_minus_pct` |
| `beam_profile` | none (single pass) | `profile`: `s`, `energy_mev`, `size_x_m`, `size_y_m`, `size_z_m` |
| `bpm_readings` | none (single pass) | `bpms`: `bpm`, `s`, `x_m`, `y_m`, `phase_advance_deg` |

An engine may add scalars, columns and tables beyond these.

The last two are a single-pass model's only analyses: no energy, no tunes, no
chromaticity, no closed orbit. Their values are the state the simulator
serves at `read_at`, so two reads can differ; quote `read_at` with them.
`size_*_m` are rms beam sizes and `energy_mev` the kinetic energy along the
line. A cell is null where the simulator serves no value. BPM phase is shown
only as the advance between neighbouring BPMs at equal frequency, never as an
absolute phase; a BPM whose advance is null has none to show.

The chromatic orders are derivatives of the tune at zero momentum offset `d`,
from a cubic fitted to `tune_vs_dp`: `nu = nu0 + xi1*d + xi2*d^2/2 +
xi3*d^3/6`, with `chromaticity` = `xi1`, `chromaticity2` = `xi2` and
`chromaticity3` = `xi3`. The tunes of `tune_vs_dp` are fractional; a gap in
the curve is an offset with no stable optics.

## Say where a number comes from

Engines differ: pyAT's default bend pass and finite-difference steps give a
chromaticity that differs from elegant's. Always name the `engine`, and the
`engine_settings` and `settings` when they are not empty, with a number you
quote. Never mix numbers from two models or two energies in one statement
without saying so.

## Files

`lattice_export` returns `filename` and `content` (CSV, or ASCII SDDS with
`format="sdds"`). Both carry the model, analysis, engine, deck hash and the
scalars in their header. A single-pass model's export is a fresh read with
its own `read_at` in the header and no deck hash; its values may differ from
an earlier `lattice_result`, and it is refused while the analysis is
unavailable. To hand the operator a file, write `content` to a
file of that name with the workspace tools; if `truncated` is true, tell the
operator to use the panel's download button instead.
