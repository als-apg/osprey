.. _architecture-toolkits:

Integrated Toolkits
===================

Part of what the agent does at a facility is done by an existing toolkit, not
by OSPREY's own code: a measurement by pyAML, a plan by Bluesky, a tuning run
by the optimizer. Three such toolkits are integrated today:

- `pyAML <https://pyaml.readthedocs.io>`_, the Python Accelerator Middle
  Layer, from the light-source laboratories: measurement and correction
  routines.
- `Bluesky <https://blueskyproject.io/>`_, from experiment control: plans, a
  queue and run records.
- The optimizer, which runs `Xopt <https://github.com/xopt-org/Xopt>`_ to tune
  machine variables against an objective.

Integrated means four things here: a description written from the facility
file, hardware access through the connector, gated tools for the agent, and a
place in the run lock. pyAML and Bluesky have all four. Today the optimizer
has two, connector access and gated tools; the description and the run lock
are not there yet.

.. raw:: html
   :file: ../_diagrams/toolkits.html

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
     - a device file for the Bluesky worker, when the deployment runs a
       Bluesky lane
     - none; an admin makes its environments in the OPTIMIZER panel, or they
       are YAML files a person writes, or installed plugins
   * - Hardware access through the connector
     - ``pyaml-cs-osprey``, a pyAML control-system backend, instead of pyAML's
       own
     - connector devices
     - for an environment from the panel or a file, every read and write; a
       plugin is expected to do the same, and nothing checks that it does
   * - Gated tools for the agent
     - ``pyaml_measure`` and ``pyaml_apply`` pass the write verdict and the
       approval prompt; the other three tools only read
     - ``queue_add`` and ``queue_start`` pass the write verdict and the
       approval prompt
     - the agent drafts a run and a person starts it; ``pause_job`` and
       ``cancel_job`` ask for approval
   * - The run lock
     - held by a measurement and by an applied correction
     - held by a plan from its first write
     - not taken

**A description.** A change to the facility description reaches pyAML and
Bluesky at the next build, with no second edit. :doc:`facility-file` lists
every view the build writes. A facility that already has a pyAML configuration
runs ``osprey facility import pyaml CONFIGURATION`` once; pyAML then runs on
the view the build writes, not on the configuration that was imported. An
optimizer environment names its setpoint and readback channels itself: an
admin makes it in the OPTIMIZER panel or writes it as a file, and the build
writes neither.

**Hardware access.** A write that goes through the connector is an ordinary
write: checked against the channel limits, verified and recorded. That holds
for pyAML, for a Bluesky plan and for an optimizer environment made in the
panel or written as a file. An
optimizer plugin, which a deployment enables by name, writes with its own
code; enabling one trusts it to use the connector.

**Gated tools.** The pyAML and Bluesky tools that set hardware in motion pass
the :doc:`safety-chain`. The agent cannot start, resume or restore an
optimizer run. A person starts it from the OPTIMIZER panel, and the run then
writes under a write authorization of its own
(:ref:`how-to-write-from-a-program`).

**The run lock.** A pyAML measurement, an applied correction and a Bluesky
plan that writes hold the same lock on their control target, so one of them
drives a target at a time. On a busy target ``pyaml_measure`` or
``pyaml_apply`` is refused before it starts, and a plan fails before its first
write is sent. The lock does not keep an optimizer run off a target that a
pyAML tool or a plan holds; keeping them apart is up to the operator. A plan
on an external-worker Bluesky lane takes no lock either.
:ref:`reference-guarded-run` has the lock and what a stopped run leaves.

What the agent reaches
----------------------

The routines stay the toolkit's: ``pyaml_measure`` runs one of pyAML's tuning
tools, and a plan runs on Bluesky's RunEngine. The agent reaches a part of
each toolkit:

- **pyAML:** it measures response matrices, dispersion and chromaticity, and
  corrects tune and chromaticity. pyAML's orbit and trajectory correction have
  no tool.
- **Bluesky:** the shipped plans ``orm``, ``grid_scan`` and
  ``orbit_bump_sweep``, and plans written for a session.
- **Optimizer:** a draft of a run, and its results read back.

.. seealso::

   :doc:`/how-to/pyaml/index`
      Ask for a measurement or a correction, and what happens to the machine
      while it runs.

   :doc:`/how-to/bluesky/index`
      Plans, the queue and what needs arming.

   :ref:`how-to-optimizer`
      Compose, approve and watch an optimizer run, and make the environments
      it may use.

   :ref:`profile-optimizer`
      The ``optimizer:`` section, the launch token and the write
      authorization a run writes under.

   :doc:`mcp-servers`
      The tools of the ``python``, ``bluesky`` and ``optimizer`` servers.
