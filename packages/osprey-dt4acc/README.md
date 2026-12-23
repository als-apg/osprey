# osprey-dt4acc

A [dt4acc-lib](https://pypi.org/project/dt4acc-lib/) simulation engine for the
OSPREY virtual accelerator. dt4acc-lib holds a pyAT lattice, takes writes to
its elements' properties and solves the ring's closed orbit, optics and tunes.
A facility build reaches the engine by the name `dt4acc`, through the
`osprey_connectors.simulation.engines` entry-point group. It carries none of
the OSPREY framework and imports neither the framework nor dt4acc-lib when it
is imported.

## Install

The package is not published on PyPI. Install it from a checkout of the
[OSPREY repository](https://github.com/als-apg/osprey):

```
pip install ./packages/osprey-dt4acc
```

`uv sync` in the checkout installs it into the workspace environment.

dt4acc-lib is not a dependency of the package. The environment that solves a
lattice installs it beside the package, by name, at the version the engine is
tested with:

```
pip install "dt4acc-lib==2.0.0a1"
```

A machine that runs the engine declares the package and that pin side by side
in its `simulation/engines.yaml` (see
[Declaring the engine in a machine](#declaring-the-engine-in-a-machine)).

In the checkout, the package's `lib` dependency group carries that pin. This
syncs the workspace environment to the package and the library, removing what
the package does not need; a plain `uv sync` restores the full environment:

```
uv sync --package osprey-dt4acc --group lib
```

## Licence

The package is BSD-3-Clause. It imports dt4acc-lib, which is GPL-3.0, at run
time, when a lattice is solved; it carries none of the library's code. An
environment or image that installs the library beside the package carries
GPL-licensed code.

## Stability

The package is not released: it has no tags and no version to pin, and its
settings and Python API may change with any commit. It depends on
`osprey-connectors` for the engine contract, on `osprey-facility` for the
facility build's refusals, and on pyAT (`accelerator-toolbox`) to read the
deck, each at the floor its `pyproject.toml` states.

## Public API

The modules below are the package's public API; every other module is
private. Each names the one consumer it serves: a *fork/tool* that uses the
engine without the framework, or the *engine group* (the facility build that
loads the engine by name). Each public module lists its public names in
`__all__`. `osprey_dt4acc.__version__` is the installed distribution's
version (`0.0.postN+g…`, numbered from the checkout it was built in), or
`0.0.0+unbuilt` in a source tree with no install.

| Module | Consumer |
|---|---|
| `osprey_dt4acc` | fork/tool |
| `osprey_dt4acc.engine` | engine group |

`osprey_dt4acc.engine` is the plug-in. A facility build calls `prepare`,
`locate`, `element_index`, `deck_length`, `describe`, `start_values` and
`error_variables` (each element wired with a `main_strength` or multipole
setpoint is displaceable by `dx` and `dy`, in metres, up to 10 mm; each error
is an `ErrorSlot`), and, for the pyAML view, `polynomial_kicks` (the deck with
named kicks carried as dipole polynomials); the virtual accelerator calls
`build` (a served LUME model), `undefined` (the readings a ring with no
closed orbit leaves without a value, and why) and `response_matrix` (orbit
only; returns a `ResponseMatrix`). `error_text` reports a failed build in one
line. `NoClosedOrbit` is the engine's one solve error (`SOLVE_ERRORS`) and
`RequestRefused` its one refusal (`REFUSAL_ERRORS`, a `ValueError`). `ENGINE`
is the name the engine is registered under, `SOLVE` the one solve mode a
`Prepared` states (`periodic`), and `deck_format` (`pyat`) says the deck is a
lattice file `at.load_lattice` reads. The model `build` returns is read through its
LUME interface, so its class is not public; an element id that no element or
several hold stops the facility build with a `FacilityBuildError`
(`osprey_facility.errors`), which is how a caller catches it.

## Declaring the engine in a machine

The engine runs only in the virtual accelerator's image, so a machine declares
it with dt4acc-lib in its `simulation/engines.yaml`
([Engine packages: the machine's own code](https://als-apg.github.io/osprey/how-to/control-systems/machine-repository.html#machine-repository-engine-packages)):
this package as a `wheel:` built with `uv build --package osprey-dt4acc` in an
OSPREY checkout, and dt4acc-lib as one exact pin:

```yaml
packages:
  - wheel: wheels/osprey_dt4acc-0.0.post1+g1a2b3c4-py3-none-any.whl   # the file uv build wrote
  - requirement: dt4acc-lib==2.0.0a1
```
