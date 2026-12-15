# osprey-pyorbit

A [PyORBIT3](https://github.com/PyORBIT-Collaboration/PyORBIT3) simulation
engine for the OSPREY virtual accelerator. A facility build reaches it by the
engine name `pyorbit`, through the `osprey_connectors.simulation.engines`
entry-point group. It carries none of the OSPREY framework and imports neither
the framework nor PyORBIT3 when it is imported.

## Install

The package is not published on PyPI. Install it from a checkout of the
[OSPREY repository](https://github.com/als-apg/osprey):

```
pip install ./packages/osprey-pyorbit
```

`uv sync` in the checkout installs it into the workspace environment.

PyORBIT3 is not a dependency of the package: it builds from source against
FFTW, so the environment that tracks a beam installs it beside the package.
Everything that does not track a beam runs without it.

## Stability

The package is not released: it has no tags and no version to pin, and its
settings and Python API may change with any commit. It depends on
`osprey-connectors` for the engine contract and on `osprey-facility` for the
facility build's refusals, each at the floor its `pyproject.toml` states.

## Public API

The modules below are the package's public API; every other module is
private. Each names the one consumer it serves: a *fork/tool* that uses the
engine without the framework, or the *engine group* (the facility build that
loads the engine by name). Each public module lists its public names in
`__all__`. `osprey_pyorbit.__version__` is the installed distribution's
version (`0.0.postN+g…`, numbered from the checkout it was built in), or
`0.0.0+unbuilt` in a source tree with no install.

| Module | Consumer |
|---|---|
| `osprey_pyorbit` | fork/tool |
| `osprey_pyorbit.engine` | engine group |
| `osprey_pyorbit.model` | fork/tool |
| `osprey_pyorbit.lattice` | fork/tool |
| `osprey_pyorbit.tracking` | fork/tool |
| `osprey_pyorbit.rf` | fork/tool |

`osprey_pyorbit.engine` is the plug-in: the functions a facility build calls,
`build` (a served LUME model), `response_matrix` (orbit only) and the errors
they raise. `osprey_pyorbit.model.build_model` builds the same tracked model
without a facility build; `lattice.build_lattice`, `tracking.Tracker` and the
`rf` helpers are the steps it is made of.

## The model record

A model in `simulation/models.yaml` names the engine, an Open XAL `.xdxf`
deck, and a `pyorbit` settings block:

```yaml
- name: LINE
  engine: pyorbit
  deck: simulation/decks/line.xdxf
  settings:
    pyorbit:
      solve: single_pass
      path: LINE
      beam:
        kinetic_energy_mev: 2.5
        twiss:
          x: {alpha: 0.0, beta: 1.0, emittance: 1.0e-6}
          y: {alpha: 0.0, beta: 1.0, emittance: 1.0e-6}
          z: {alpha: 0.0, beta: 1.0, emittance: 1.0e-6}
```

### Settings

| Key | Value | Unit | Default |
|---|---|---|---|
| `solve` | always `single_pass`: the beam is tracked once along the path | | required |
| `path` | a combo-sequence id, a sequence id, or a list of sequence ids, each starting where the previous one ends | | required |
| `field_maps` | each `fieldMapFile` name a field-map cavity on the path uses, mapped to its file, relative to the deck | | `{}` |
| `beam.kinetic_energy_mev` | the beam's kinetic energy at the path's start | MeV | required |
| `beam.twiss.<plane>` | `alpha`, `beta` and the rms geometric `emittance` of each plane `x`, `y` and `z`; `z` in Open XAL's `(z, z')` | `beta` m, `emittance` m rad | required |
| `beam.mass_mev` | the particle's rest energy | MeV | `938.27208816` (proton) |
| `beam.charge` | the particle's charge | e | `1.0` |
| `particles` | macro-particles per bunch | | `1000` |
| `current_ma` | the beam current; `0` carries no space charge | mA | `0.0` |
| `space_charge` | `off`, `ellipse` or `fft3d` | | `ellipse` |
| `seed` | the bunch's random seed, so a rebuild tracks the same bunch | | `1` |
| `aperture_m` | the aperture radius of an element the deck states none for | m | `0.02` |

The defaults are in `osprey_pyorbit.defaults`. `particles` and
`space_charge` are the smallest values that keep the rms sizes within 20 % of
the reference runs (see [Accuracy](#accuracy)); a model that needs more
states them.

A path is checked against the deck when the facility builds: an unknown path,
sequences that do not join, an unknown element, an element type the engine
cannot model on the path, or a field-map name missing from `field_maps` stops
the build with the element and the remedy named.

### Wiring

A wiring record names a deck `element` and an `engine` block. Writable
variables carry deck units; a conversion from hardware units belongs in the
record's calibration, never in the engine.

| Element | `engine` block | Value |
|---|---|---|
| cavity (its sequence id) | `attribute: amp` | amplitude on the deck's `rfcavity@amp` scale |
| cavity | `attribute: phase` | phase in degrees, referred to the first gap's centre (thin gaps) or the map's entrance (field map) |
| quadrupole | `attribute: field` | gradient in T/m |
| corrector | `attribute: field`, `axis: x` or `y` | field in T |
| BPM | `axis: x` or `y` | beam centroid in m |
| BPM | `axis: phase` | arrival phase in degrees at the BPM's own frequency, wrapped to (-180, 180] |
| BPM | `axis: phase_advance` | phase advance in degrees from the upstream neighbour BPM on the path, unwrapped; NaN for the path's first BPM, when that neighbour is not wired, reads at another frequency, or either BPM has no reading |
| none | `attribute: energy` | kinetic energy along the path in MeV (waveform) |
| none | `attribute: size`, `axis: x`, `y` or `z` | rms size along the path in m (waveform) |
| none | `attribute: s` | deck s in m at which the path's waveforms of the same shape are sampled, from the path's entrance to its end (waveform) |

A record that reads a writable element's attribute is its readback. A write
re-tracks the beam from the element it changes; a write that leaves no beam
(every particle lost, or the energy collapsed) is refused and the previous
outputs stay.

## Accuracy

The engine is compared with Open XAL envelope runs of a reference linac
(`tests/engines/pyorbit_acceptance/`), on that deck's path up to its first
field-map cavity: at zero current, at a space-charge current, and with beams
offset by ±0.1 mm. The reference runs are linear envelope runs without
apertures, so the engine is compared in the regime where a particle bunch
behaves as that envelope: the emittances are scaled down so the bunch sees
only the linear part of each field, the current is scaled so the rms envelope
equation is unchanged, apertures are removed, and the sizes are scaled back
before they are compared. In that regime:

- kinetic energy agrees within 1e-3 relative on every run;
- rms sizes in x, y and phase within 10 % on the zero-current and
  space-charge runs (within 20 % at the served defaults);
- BPM centroids of the offset beams within 10 % or 0.01 mm, whichever is larger;
- the phase advance between neighbouring BPMs within 2e-3 relative on every run,
  both as the difference of the wrapped `axis: phase` readings and as the
  `axis: phase_advance` the engine serves.

The phase advance is the accepted phase quantity. A BPM's absolute
`axis: phase` depends on where the track's clock starts and is not compared
with the reference: it is not accepted.

Each thin RF gap maps a particle area-preservingly in `(z/beta, dE)`: a bunch
small against the RF bucket keeps its rms longitudinal emittance in those
coordinates through a cavity.

Nothing here states how the engine compares with the reference for a beam
large enough to reach the non-linear part of the fields, for particle loss on
apertures, or for field-map cavities: the reference runs do not state them.

### Known deviations

One acceptance row misses its band. On the whole reference path, at 62.5 mA
and the reference fidelity, the rms SizeX downstream of the spoke section is
13.7 % from the reference, against a 10 % band. The reference integrates each
spoke field map with fixed-step RK4 at about 9.9 mm, too coarse for the spoke
map's field gradient: it carries a focusing error of 1 to 2.6 % per spoke
cavity, where the engine agrees with a converged integration. That error
accounts for about 3 of the 3.7 points; the remaining under 1 point is
unexplained. The row stays in the acceptance suite as an expected failure; the
band is not widened and the reference's step error is not reproduced.

## Declaring the engine in a machine

The engine runs only in the virtual accelerator's image, so a machine declares
it with PyORBIT3 in its `simulation/engines.yaml`
([Engine packages: the machine's own code](https://als-apg.github.io/osprey/how-to/control-systems/machine-repository.html#machine-repository-engine-packages)):
PyORBIT3 as a `path:` -- a git submodule of the
[PyORBIT3 repository](https://github.com/PyORBIT-Collaboration/PyORBIT3) at
its `3.1` tag, compiled against FFTW -- and this package as a `wheel:` built
with `uv build --package osprey-pyorbit` in an OSPREY checkout (the
repository's CI uploads the same wheel as a build artifact):

```yaml
packages:
  - path: engines/pyorbit3
    system:
      build: [libfftw3-dev, pkgconf]
      run: [libfftw3-double3]
  - wheel: wheels/osprey_pyorbit-0.0.post1+g1a2b3c4-py3-none-any.whl   # the file uv build wrote
```

`system.run` names packages of the Debian release the virtual accelerator
image is built on.
