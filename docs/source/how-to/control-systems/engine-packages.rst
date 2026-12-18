.. _how-to-engine-packages:

=======================
Use an Engine Package
=======================

An engine package is a simulation engine that lives outside the ``osprey``
distribution. A machine declares it, and the virtual accelerator serves the
machine's models on it. The OSPREY repository carries two: a PyORBIT engine
for a linac tracked once along its path, and a dt4acc engine for a storage
ring.

.. dropdown:: What You'll Learn
   :color: primary
   :icon: book

   - What an engine package is, and where it runs
   - The two rules the image build applies to what a declaration installs
   - The PyORBIT engine: what it models and how a machine declares it
   - The dt4acc engine: what it models, how a machine declares it, what can
     be wired, and what it does not support
   - The licence of the dt4acc engine's library

   **Prerequisites:** a machine with a facility tree, and the virtual
   accelerator serving it (see :doc:`use-virtual-accelerator`).

What an engine package is
=========================

An engine package is a Python package that registers an engine plug-in under
the ``osprey_connectors.simulation.engines`` entry-point group. A model record
names the engine by its registered name. The contract a plug-in implements is
:ref:`extending-lume-model`.

A machine declares the package in ``simulation/engines.yaml``, under its
machine root: a source directory in the tree (``path:``), a wheel in the tree
(``wheel:``) or one exact pin from the package index (``requirement:``).
``osprey build`` installs the declared packages into the virtual accelerator
image and runs every engine call there, both when it checks the facility tree
and while the container serves. The Python ``osprey`` itself runs in does not
receive them. The declaration's forms and what the build refuses are in
:ref:`machine-repository-engine-packages`.

A model on a declared engine is served by the container. ``osprey build``
refuses ``serving: in_process`` for it.

Neither engine package is published on PyPI. A machine declares each one as a
wheel built in an OSPREY checkout, as each section below shows.

What the image build installs
=============================

The image build installs the declared packages into an image that already
carries the virtual accelerator's own distributions. Two rules hold for what a
declaration installs:

**Nothing uploaded in the seven days before the declaration was committed.**
Every distribution the declaration newly pulls in is resolved against an
upload-time cutoff: the commit time of ``simulation/engines.yaml`` minus seven
days. For a declaration that is not committed, or changed since its last
commit, the cutoff is the time the host first staged it minus seven days. A
release uploaded after the cutoff is not resolved. When a declared pin
or one of its dependencies has no release before the cutoff, the image build
fails and names it. Commit the declaration once the release is seven days
old, or pin an older release.

**No distribution the image carries changes version.** A declaration may add
distributions. It may not upgrade or downgrade one the image already carries,
such as pyAT or NumPy. The image build installs with the carried versions as
constraints, and fails naming the distribution that would move. A package that needs another version of a
carried distribution cannot be declared as it is.

The PyORBIT engine
==================

The ``pyorbit`` engine tracks a particle bunch once along a path of an Open XAL
``.xdxf`` deck with `PyORBIT3 <https://github.com/PyORBIT-Collaboration/PyORBIT3>`_,
with or without space charge. It serves corrector, quadrupole and cavity setpoints, the
beam centroid, arrival phase and phase advance at each BPM, and the kinetic
energy and rms sizes along the path as waveforms. The package is
``packages/osprey-pyorbit`` in the OSPREY repository.

PyORBIT3 is not a dependency of the package. It builds from source against
FFTW, so the machine declares it beside the engine: PyORBIT3 as a ``path:``
(a git submodule of the PyORBIT3 repository at its ``3.1`` tag), and the
engine as a ``wheel:`` built with ``uv build --package osprey-pyorbit`` in an
OSPREY checkout:

.. code-block:: yaml
   :caption: facility/simulation/engines.yaml

   packages:
     - path: engines/pyorbit3
       system:
         build: [libfftw3-dev, pkgconf]
         run: [libfftw3-double3]
     - wheel: wheels/osprey_pyorbit-0.0.post1+g1a2b3c4-py3-none-any.whl   # the file uv build wrote

A model names the engine and its deck in ``simulation/models.yaml``:

.. code-block:: yaml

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

The settings, the wiring vocabulary and the engine's accuracy against Open XAL
are in the package's ``README.md``.

Not supported:

- A ring. The engine tracks once along a path (``solve: single_pass``).
- Faults. The engine declares none, so a scenario cannot fault one of its
  models.
- A response matrix other than the orbit's.

A write that leaves no beam (every particle lost, or the energy collapsed) is
refused, and the previous readings stay.

The dt4acc engine
=================

The ``dt4acc`` engine solves a storage ring with `dt4acc-lib
<https://pypi.org/project/dt4acc-lib/>`_, the simulation library of the dt4acc
digital-twin framework, on a pyAT lattice. Its readings are the closed orbit,
optics and tunes of the ring as set. The package is ``packages/osprey-dt4acc`` in
the OSPREY repository.

Licence
-------

The engine package is BSD-3-Clause. It imports dt4acc-lib, which is GPL-3.0,
at run time; it carries none of the library's code. A facility build installs
the library only into the virtual accelerator image. An image that carries the library
carries GPL-licensed code.

Declare the engine
------------------

dt4acc-lib is not a dependency of the engine package, and the package has no
extra that pulls it in. The machine declares the engine and the library side
by side: the engine as a ``wheel:`` built with
``uv build --package osprey-dt4acc`` in an OSPREY checkout, and the library as
one exact pin:

.. code-block:: yaml
   :caption: facility/simulation/engines.yaml

   packages:
     - wheel: wheels/osprey_dt4acc-0.0.post1+g1a2b3c4-py3-none-any.whl   # the file uv build wrote
     - requirement: dt4acc-lib==2.0.0a1

``2.0.0a1`` is a pre-release, and it is the one version the engine is tested
with. The engine refuses any other installed version, and the facility build
stops naming both. The library solves on the pyAT the image already carries.

To run the engine's tests in an OSPREY checkout, the package's ``lib``
dependency group carries the same pin:

.. code-block:: bash

   uv sync --package osprey-dt4acc --group lib

This syncs the environment to the package, its test dependencies and the
library, removing what the package does not need. A plain ``uv sync`` restores the full
environment.

Name the engine in the model
----------------------------

A model names the engine and a pyAT deck in ``simulation/models.yaml``. The
deck is a lattice file ``at.load_lattice`` reads, and it states the beam
energy. The engine takes no settings: the model states none.

.. code-block:: yaml
   :caption: facility/simulation/models.yaml

   - name: RING
     engine: dt4acc
     deck: simulation/decks/ring.json
     wiring:
       - address: RING:HCM01:KICK:SP
         element: HCM_01
         engine: {property: x_kick}
       - address: RING:HCM01:KICK:RB
         element: HCM_01
         engine: {property: x_kick}
       - address: RING:QF01:K1:SP
         element: QF_01
         engine: {property: main_strength}
       - address: RING:RF:FREQUENCY:SP
         element: RF
         engine: {property: frequency}
       - address: RING:BPM01:POSITION:X
         element: BPM_01
         engine: {result: orbit, axis: x}
       - address: RING:BPM01:BETA:X
         element: BPM_01
         engine: {result: twiss, parameter: beta, axis: x}
       - address: RING:TUNE:X
         engine: {result: tune, axis: x}

Each setpoint channel in ``records/channels.yaml`` states its role and its
readback:

.. code-block:: yaml
   :caption: facility/records/channels.yaml

   - {id: RING:HCM01:KICK:SP, role: setpoint, pair: RING:HCM01:KICK:RB}
   - {id: RING:HCM01:KICK:RB}

A record's ``element`` is the element's ``UUID`` attribute when the deck
carries one, else its ``FamName``. An id that matches no element, or more than
one, stops the build.

What can be wired
-----------------

A record's ``engine`` block names either a ``property`` of its element or a
``result`` of the solve. A property record whose channel has
``role: setpoint`` is a setpoint; any other is a readback of the value the
element holds.

.. list-table::
   :header-rows: 1
   :widths: 40 25 35

   * - ``engine`` block
     - Element
     - Value
   * - ``{property: x_kick}``, ``{property: y_kick}``
     - corrector
     - kick in rad
   * - ``{property: main_strength}``
     - quadrupole, sextupole, octupole
     - normalised strength: K in m\ :sup:`-2`, H in m\ :sup:`-3`, the
       octupole term in m\ :sup:`-4`
   * - ``{property: frequency}``
     - RF cavity
     - frequency in Hz
   * - ``{property: voltage}``
     - RF cavity
     - voltage in V
   * - ``{result: orbit, axis: x}`` or ``y``
     - any
     - closed orbit at the element's entrance, in m
   * - ``{result: twiss, parameter: beta, axis: x}`` or ``y``
     - any
     - beta function at the element's entrance, in m
   * - ``{result: twiss, parameter: alpha, axis: x}`` or ``y``
     - any
     - alpha at the element's entrance
   * - ``{result: twiss, parameter: nu, axis: x}`` or ``y``
     - any
     - phase advance from the deck's first element to this one's entrance, in
       rad; not a tune
   * - ``{result: tune, axis: x}`` or ``y``
     - none
     - the ring's fractional tune

The units are the ones a channel serves when its record states no
calibration. A record's calibration maps them to hardware units.
``energy_scaling: brho`` is accepted and scales by 1: the model stays at the
deck's energy. Any ``energy_scaling`` other than ``brho`` or ``none`` stops the
build.

Faults
------

Each element wired with a ``main_strength`` setpoint carries two faults: its
horizontal displacement ``dx`` and its vertical displacement ``dy``, in
metres, up to 10 mm either way. A scenario names them by element id:

.. code-block:: yaml

   faults:
     RING:
       QF_01/dx: 1.0e-4

No other element carries a fault. Scenarios are described in
:ref:`how-to-run-scenarios`.

When a write leaves no closed orbit
-----------------------------------

A write that leaves the ring with no closed orbit is kept. Setpoints and
readbacks go on serving what was written. Every orbit, twiss and tune reading
is served undefined, and the model's ``<code>:SIM:<model>:STATUS`` channel
names the cause. The next write that gives the ring a closed orbit again
brings the readings back, with no restart.

A deck with no closed orbit as written stops the facility build.

What stops the build
--------------------

``osprey build`` stops, naming the model or the wiring record, on:

- an element id that matches no element of the deck, or more than one;
- a deck that states no beam energy, or that pyAT cannot load;
- a deck with no closed orbit as written;
- a model that states settings;
- a ``property`` or ``result`` outside the table above;
- a record that states ``sum``;
- a ``result`` record on a setpoint channel;
- a ``tune`` record that names an element, or an ``orbit`` or ``twiss`` record
  that names none;
- an ``energy_scaling`` other than ``brho`` or ``none``;
- a calibration with no way back to hardware units: a table curve, or a
  linear curve of gain 0, that states no ``inverse``;
- a property on an element type that does not take it, such as
  ``main_strength`` on a dipole;
- an RF ``frequency`` or ``voltage`` setpoint on a ring not solved in 6D (an
  active cavity, radiation on), where it would move nothing;
- dt4acc-lib missing from the image, or a version other than ``2.0.0a1``.

Not supported
-------------

- Rolled elements: the faults are horizontal and vertical displacement only.
- Turn-by-turn readings and injection.
- ``main_strength`` on a dipole.
- A response matrix other than the orbit's.
