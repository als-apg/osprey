.. _architecture-pyaml:

pyAML Under OSPREY
==================

OSPREY hosts two toolkits that their communities already know.
`pyAML <https://pyaml.readthedocs.io>`_, the Python Accelerator Middle Layer,
comes from the light-source laboratories and holds their machine-physics
routines. `Bluesky <https://blueskyproject.io/>`_ comes from experiment
control and holds plans, a queue and run records. Both are guests: each keeps
its own vocabulary and its own tools.

OSPREY gives each guest the same three things: a description written from the
facility file, hardware access through the connector, and gated tools for the
agent. This page shows that arrangement for pyAML, with Bluesky beside it
because the arrangement is the same.

.. raw:: html
   :file: ../_diagrams/pyaml-two-toolkits.html

What the host gives
-------------------

**A description.** Neither toolkit's description of the machine is written by
hand. ``osprey build`` writes both from the facility file: a pyAML
configuration for each served model that names a deck and has a measurement
file, and a device file for the Bluesky worker when the render runs a Bluesky
lane. A change to the facility description reaches both toolkits at the next
build, so the two do not drift apart. :doc:`facility-file` lists every view
the build writes.

**Hardware access.** pyAML runs on ``pyaml-cs-osprey``, a pyAML control-system
backend installed with OSPREY. Its devices read and write through the OSPREY
connector instead of pyAML's own backends, and the devices of a Bluesky plan
do the same. A write from either toolkit is therefore an ordinary write:
checked against the channel limits, verified and recorded.

**Gated tools.** The agent reaches pyAML through four tools on the ``python``
server, registered when the build wrote a pyAML configuration:
``pyaml_measure``, ``pyaml_correct``, ``pyaml_apply`` and
``model_response_matrix``. It reaches Bluesky through the ``bluesky`` server,
which a deployment enables. The tools that set hardware in motion
(``pyaml_measure``, ``pyaml_apply``, ``queue_add``, ``queue_start``) pass the
writes check and the approval step of the :doc:`safety-chain`; the pyAML
prompt lists every setpoint the call writes. Skills teach the agent each
toolkit's tools.

The two guests also share one **run lock**. A pyAML measurement, an applied
correction and a Bluesky plan that writes hold the same lock on their control
target, so one run drives a target at a time, whichever toolkit started it. A
pyAML tool that finds the target busy is refused before it starts, and a plan
fails before its first write is sent. :ref:`reference-guarded-run` has the
lock and what a stopped run leaves.

What stays the toolkit's own
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * -
     - pyAML
     - Bluesky
   * - It brings
     - its measurement and correction routines, on its own configuration
       format
     - its plans, RunEngine, queue server and run records
   * - Its description
     - ``configuration.yaml`` per measured model
     - one device file
   * - Its hardware access
     - ``pyaml-cs-osprey``
     - connector devices
   * - Through the agent
     - response matrices, dispersion and chromaticity measured; tune and
       chromaticity corrected
     - the shipped plans ``orm``, ``grid_scan`` and ``orbit_bump_sweep``, and
       plans written for a session

The routines are the toolkit's. ``pyaml_measure`` runs one of pyAML's tuning
tools, and ``pyaml_correct`` stores the strength change pyAML's correction
tool proposes. OSPREY adds the approval, the lock and the record around them.

Not everything pyAML offers is reachable. The agent corrects the tune and the
chromaticity; pyAML's orbit and trajectory correction have no tool. A
deployment adds a measurement of its own as a kind
(:doc:`/how-to/pyaml/register-a-measurement-kind`).

From a configuration to a correction
------------------------------------

#. **Import.** A facility that already has a pyAML configuration runs
   ``osprey facility import pyaml CONFIGURATION``. The import writes the
   configuration as sources of the facility description and prints what it
   mapped, what pyAML does not state, and what it could not express. A
   facility without one writes the description by hand
   (:doc:`/how-to/describe-your-facility`) or imports a MATLAB Middle Layer
   export (:doc:`/how-to/import-mml-export`).
#. **Build.** ``osprey build`` makes the facility file from the sources and
   writes the pyAML configuration from it. pyAML runs on the configuration the
   build wrote, not on the one that was imported.
#. **Measure, or compute a correction.** ``pyaml_measure`` steps setpoints, so
   it is a write. ``pyaml_correct`` only reads: it computes a tune or
   chromaticity correction and stores it as a record, with every setpoint's
   value before and after.
#. **Apply.** ``pyaml_apply`` writes the record's setpoints as one batch,
   after the approval step and under the run lock. It refuses a record
   computed on another configuration, or one whose starting setpoints the
   machine no longer holds.

.. seealso::

   :doc:`/how-to/pyaml/index`
      Ask for a measurement or a correction, and what happens to the machine
      while it runs.

   :doc:`/how-to/bluesky/index`
      The other guest: plans, the queue and what needs arming.

   :ref:`reference-guarded-run`
      The run lock both toolkits hold.

   :ref:`A pyAML tool <architecture-safety-chain-pyaml-tool>`
      The gates on a pyAML write, among the other write paths.

   :ref:`executor-measurement-tools`
      Every parameter and result field of the four pyAML tools.

   :ref:`osprey facility import <cli-osprey-facility>`
      The import commands, ``pyaml`` among them.
