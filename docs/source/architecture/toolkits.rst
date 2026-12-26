.. _architecture-toolkits:

Integrated Toolkits
===================

OSPREY integrates three toolkits that their communities already know.
`pyAML <https://pyaml.readthedocs.io>`_, the Python Accelerator Middle Layer,
comes from the light-source laboratories and holds their machine-physics
routines. `Bluesky <https://blueskyproject.io/>`_ comes from experiment
control and holds plans, a queue and run records. The optimizer runs
`Xopt <https://github.com/xopt-org/Xopt>`_ to tune machine variables against
an objective. Each keeps its own vocabulary and its own routines.

Integrated means four things here: a description written from the facility
file, hardware access through the connector, gated tools for the agent, and a
place in the run lock. pyAML and Bluesky have all four. The optimizer has two:
connector access and gated tools.

.. raw:: html
   :file: ../_diagrams/toolkits.html

What OSPREY provides
--------------------

.. list-table::
   :header-rows: 1
   :widths: 19 27 27 27

   * -
     - pyAML
     - Bluesky
     - Optimizer
   * - A description written by ``osprey build`` from the facility file
     - a pyAML view for each simulated model that names a deck and has a
       measurement file
     - a device file for the Bluesky worker, when the render runs a Bluesky
       lane
     - none; its environments are YAML files a person writes, or installed
       plugins
   * - Hardware access through the connector
     - ``pyaml-cs-osprey``, a pyAML control-system backend, instead of pyAML's
       own
     - connector devices
     - for an environment file, every read and write; a plugin is expected to
       do the same, and nothing checks that it does
   * - Gated tools for the agent
     - ``pyaml_measure`` and ``pyaml_apply`` pass the writes check and the
       approval prompt; ``pyaml_measure_preview`` and ``pyaml_correct`` only
       read
     - ``queue_add`` and ``queue_start`` pass the writes check and the
       approval prompt
     - the agent drafts a run and a person starts it; ``pause_job`` and
       ``cancel_job`` ask for approval
   * - The run lock
     - held by a measurement and by an applied correction
     - held by a plan from its first write
     - not taken

**A description.** A change to the facility description reaches pyAML and
Bluesky at the next build, so their descriptions follow it without a second
edit. :doc:`facility-file` lists every view the build writes. An optimizer
environment names its setpoint and readback channels itself, in a file under
the profile's ``optimizer.environments_dir``; the build does not write it.

**Hardware access.** A write that goes through the connector is an ordinary
write: checked against the channel limits, verified and recorded. That holds
for pyAML, for a Bluesky plan and for an optimizer environment file. An
optimizer plugin, which a deployment enables by name, writes with its own
code; enabling one trusts it to use the connector.

**Gated tools.** The agent reaches pyAML through five tools on the ``python``
server, registered when the build wrote a pyAML view, and Bluesky and the
optimizer through servers a deployment enables. The pyAML and Bluesky tools
that set hardware in motion pass the :doc:`safety-chain`. The ``optimizer``
server holds no launch token, so the agent cannot start, resume or restore a
run. A person starts it from the OPTIMIZER panel, and the run then writes
under a write authorization of its own (:ref:`how-to-write-from-a-program`).

**The run lock.** A pyAML measurement, an applied correction and a Bluesky
plan that writes hold the same lock on their control target, so one of them
drives a target at a time. On a busy target ``pyaml_measure`` or
``pyaml_apply`` is refused before it starts, and a plan fails before its first
write is sent. An optimizer run takes no part: the lock does not keep it off
a target that a pyAML tool or a plan holds. A plan on an
external-worker Bluesky lane takes no lock either.
:ref:`reference-guarded-run` has the lock and what a stopped run leaves.

What stays the toolkit's own
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 19 27 27 27

   * -
     - pyAML
     - Bluesky
     - Optimizer
   * - It brings
     - its measurement and correction routines, on its own configuration
       format
     - its plans, RunEngine, queue server and run records
     - Xopt's search, over the environment's variables and observables
   * - Through the agent
     - response matrices, dispersion and chromaticity measured; tune and
       chromaticity corrected
     - the shipped plans ``orm``, ``grid_scan`` and ``orbit_bump_sweep``, and
       plans written for a session
     - a draft of a run, and its results read back

The routines are the toolkit's. ``pyaml_measure`` runs one of pyAML's tuning
tools, and ``pyaml_correct`` stores the strength change pyAML's correction
tool proposes; OSPREY adds the approval, the lock and the record around them.
Not everything a toolkit offers is reachable: pyAML's orbit and trajectory
correction have no tool.

From a pyAML configuration to a correction
------------------------------------------

A facility that already has a pyAML configuration runs
``osprey facility import pyaml CONFIGURATION``, which writes it as sources of
the facility description. ``osprey build`` then writes the pyAML view; pyAML
runs on that view, not on the configuration that was imported.
``pyaml_measure`` steps setpoints, so it is a write. It takes the correctors
to step as device ids. On a magnet set from shared supplies it is two calls:
``pyaml_measure_preview`` only reads and stores what the first step would
write to each supply as a record, and ``pyaml_measure`` runs on that record. A
correction is computed first and applied second: ``pyaml_correct`` only reads
and stores a tune or chromaticity correction as a record, and ``pyaml_apply``
writes the record's setpoints as one batch, after the approval prompt and
under the run lock. ``pyaml_correct`` refuses a correction that would set a
strength of a combined-function magnet.

.. seealso::

   :doc:`/how-to/pyaml/index`
      Ask for a measurement or a correction, and what happens to the machine
      while it runs.

   :doc:`/how-to/bluesky/index`
      Plans, the queue and what needs arming.

   :ref:`profile-optimizer`
      The ``optimizer:`` section, the launch token and the write
      authorization a run writes under.

   :doc:`mcp-servers`
      The tools of the ``python``, ``bluesky`` and ``optimizer`` servers.

   :ref:`reference-guarded-run`
      The run lock, who holds it and who does not.

   :ref:`osprey facility import <cli-osprey-facility>`
      The import commands, ``pyaml`` among them.
