.. _how-to-engine-packages:

=======================
Use an Engine Package
=======================

An engine package is a simulation engine that lives outside the ``osprey``
distribution. A facility declares it, and the virtual accelerator serves the
facility's models on it. The OSPREY repository carries two: a PyORBIT engine
for a linac tracked once along its path, and a dt4acc engine for a storage
ring already modelled in the dt4acc digital-twin framework. A ring with no
such model needs neither: the shipped ``pyat`` engine serves it with no
package to declare (:doc:`use-virtual-accelerator`).

.. dropdown:: What You'll Learn
   :color: primary
   :icon: book

   - What the image build accepts from a declaration
   - How a machine declares the PyORBIT engine and names it in a model
   - How a machine declares the dt4acc engine, what it can wire, and what its
     library's licence means for the image

   **Prerequisites:** a machine with a facility tree, and the virtual
   accelerator serving it (see :doc:`use-virtual-accelerator`).

Where an engine package runs
============================

A machine declares the package in ``simulation/engines.yaml``, under its
machine root, and a model names the engine the package registers.
``osprey build`` installs the package into the virtual accelerator image and
runs every engine call there; the Python ``osprey`` runs in does not receive
it, and a model on a declared engine cannot be served in process. The
declaration's forms and what the build refuses are in
:ref:`machine-repository-engine-packages`.

Neither engine package is published on PyPI. A machine declares each one as a
wheel built in an OSPREY checkout, as each section below shows.

What the image build installs
=============================

The image build installs a declaration into an image that already carries the
virtual accelerator's own distributions, under two rules:

- **Nothing uploaded in the seven days before the declaration was committed.**
  Every distribution the declaration newly pulls in is resolved against the
  commit time of ``simulation/engines.yaml`` minus seven days; for a
  declaration not yet committed, or changed since, against the time the host
  first staged it minus seven days. When a pin or one of its dependencies has
  no release before that cutoff, the build fails and names it: commit once the
  release is seven days old, or pin an older one.
- **No distribution the image carries changes version.** A declaration may add
  distributions, but not upgrade or downgrade one the image carries, such as
  pyAT or NumPy. The build fails naming the distribution that would move.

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

A write that leaves no beam (every particle lost, or the energy collapsed) is
refused, and the previous readings stay.

Not supported: a ring (the engine tracks once along a path); errors, so a
scenario cannot state an error on one of its models; a response matrix other than the
orbit's.

The dt4acc engine
=================

The ``dt4acc`` engine solves a storage ring with `dt4acc-lib
<https://pypi.org/project/dt4acc-lib/>`_, the simulation library of the dt4acc
digital-twin framework, on a pyAT lattice. Its channels are wired in dt4acc's
own terms, an element id and a property, and its readings are the closed
orbit, optics and tunes of the ring as set. The package is
``packages/osprey-dt4acc`` in the OSPREY repository.

Licence
-------

The engine package is BSD-3-Clause. It imports dt4acc-lib, which is GPL-3.0,
at run time; it carries none of the library's code. A facility build installs
the library only into the virtual accelerator image, so that image carries
GPL-licensed code.

Declare the engine
------------------

dt4acc-lib is not a dependency of the engine package. The machine declares the
engine and the library side by side: the engine as a ``wheel:`` built with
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

Name the engine in the model
----------------------------

A model names the engine and a pyAT deck in ``simulation/models.yaml``. The
deck is a lattice file ``at.load_lattice`` reads, and it states the beam
energy. The engine takes no settings.

.. code-block:: yaml
   :caption: facility/simulation/models.yaml

   - name: RING
     engine: dt4acc
     deck: simulation/decks/ring.json
     wiring:
       - inputs: [{address: RING:HCM01:KICK:SP}]
         reads: [{address: RING:HCM01:KICK:RB}]
         element: HCM_01
         engine: {property: x_kick}
       - inputs: [{address: RING:QF01:K1:SP}]
         element: QF_01
         engine: {property: main_strength}
       - inputs: [{address: RING:RF:FREQUENCY:SP}]
         element: RF
         engine: {property: frequency}
       - reads: [{address: RING:BPM01:POSITION:X}]
         element: BPM_01
         engine: {result: orbit, axis: x}
       - reads: [{address: RING:BPM01:BETA:X}]
         element: BPM_01
         engine: {result: twiss, parameter: beta, axis: x}
       - reads: [{address: RING:TUNE:X}]
         engine: {result: tune, axis: x}

A record's ``element`` is the element's ``UUID`` attribute when the deck
carries one, else its ``FamName``, and it must match exactly one element.
A property record sets the property through the channel under ``inputs`` and
reads the value the element holds through each channel under ``reads``. A
record takes one input. In ``records/channels.yaml`` a channel under
``inputs`` has ``role: setpoint``, and each wired channel is ``on`` a device
or place:

.. code-block:: yaml
   :caption: facility/records/channels.yaml

   - {id: RING:HCM01:KICK:SP, role: setpoint, pair: RING:HCM01:KICK:RB, on: {place: RING}}
   - {id: RING:HCM01:KICK:RB, on: {place: RING}}

What can be wired
-----------------

A record's ``engine`` block names either a ``property`` of its element or a
``result`` of the solve.

.. list-table::
   :header-rows: 1
   :widths: 40 25 35

   * - ``engine`` block
     - Element
     - Value
   * - ``{property: x_kick}``, ``{property: y_kick}``
     - corrector, or any magnet with a steering coil inside it
     - kick in rad
   * - ``{property: main_strength}``
     - quadrupole, sextupole, octupole; read only on a dipole
     - normalised strength: K in m\ :sup:`-2`, H in m\ :sup:`-3`, the
       octupole term in m\ :sup:`-4`; on a dipole the bending field in T
   * - ``{property: B2}`` to ``B19``, ``{property: A2}`` to ``A19``
     - any magnet
     - normal (``B``) or skew (``A``) multipole component of order *n*, in
       m\ :sup:`-n`, the dipole being order 1: ``A2`` is a skew quadrupole,
       ``B2`` on a dipole its gradient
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

A magnet is an element of pyAT type ``Dipole``, ``Quadrupole``,
``Sextupole``, ``Octupole`` or ``Multipole``. Each quantity has one property:
a magnet's own component (``B2`` on a quadrupole, ``B3`` on a sextupole,
``B4`` on an octupole) is wired as ``main_strength``, and a steering field as
``x_kick`` or ``y_kick``. A ``Multipole`` has no ``main_strength``, so an
octupole the deck types that way is wired with ``B4``. A kick starts at zero
where the deck states no ``KickAngle``. The orbit response matrix can step
every kick setpoint, on a corrector or inside a magnet.

The units are the ones a channel serves when its record states no
calibration; a record's calibration maps them to hardware units.
``energy_scaling: brho`` is accepted and scales by 1: the model stays at the
deck's energy.

Errors
------

Each magnet with a setpoint other than a kick carries two errors: its
horizontal displacement ``dx`` and its vertical displacement ``dy``, in
metres, up to 10 mm either way. A scenario names the element by id:

.. code-block:: yaml

   errors:
     elements:
       RING:
         QF_01: {dx: 1.0e-4}

No other element carries an error. The ``errors`` block is described in
:ref:`scenario-errors`.

When a write leaves no closed orbit
-----------------------------------

A write that leaves the ring with no closed orbit is kept. Setpoints and
readbacks go on serving what was written. Every orbit, twiss and tune reading
is served undefined, and the model's ``<code>:SIM:<model>:STATUS`` channel
names the cause. The next write that gives the ring a closed orbit again
brings the readings back, with no restart.

What stops the build
--------------------

``osprey build`` stops, naming the model or the wiring record, on:

- an element id that matches no element of the deck, or more than one;
- a deck that states no beam energy, that pyAT cannot load, or that has no
  closed orbit as written;
- a model that states settings;
- an ``engine`` block outside the table above, or a record with more than one input;
- a ``result`` record on a setpoint channel;
- a ``tune`` record that names an element, or an ``orbit`` or ``twiss`` record
  that names none;
- a property on an element type that does not take it, such as
  ``main_strength`` on a corrector or ``B2`` on a quadrupole;
- a ``main_strength`` setpoint on a dipole, which is read only;
- a multipole component of order *n* on an element whose deck entry holds
  fewer than *n* polynomial terms or a ``MaxOrder`` below *n* - 1;
- an RF ``frequency`` or ``voltage`` setpoint on a ring not solved in 6D (an
  active cavity, radiation on), where it would move nothing;
- an ``energy_scaling`` other than ``brho`` or ``none``;
- a calibration with no way back to hardware units: a table curve, or a
  linear curve of gain 0, that states no ``inverse``.

Not supported: rolled elements (the errors are horizontal and vertical
displacement only), turn-by-turn readings and injection, and a response
matrix other than the orbit's.
