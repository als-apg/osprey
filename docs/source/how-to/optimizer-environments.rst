.. _how-to-optimizer-environments:

===============================
Create an Optimizer Environment
===============================

The optimizer tunes the machine towards a goal. A run writes a few setpoints,
reads a measurement, and picks the next point from what it has seen so far.

An **environment** says what a run may use: the **knobs**, each with a range
and a step, and the **measurements**, one of which is the goal. A run needs an
environment. An admin creates environments in the OPTIMIZER panel. Everyone who
has the panel can use them, and so can the agent.

Creating an environment writes nothing to the machine. A run writes only after
a person starts it, and only under a :ref:`write authorization
<web-terminal-approve-program>`.

Before you start
================

The deployment needs the optimizer and its panel. Add these lines to
``profile.yml``, then run ``osprey build`` and ``osprey up``. If the file
already has ``web_panels:``, add the entry there.

.. code-block:: yaml

   optimizer: {}
   optimizer_web: {}
   web_panels:
     - optimizer

To give the agent its optimizer tools too, set
``claude_code.servers.optimizer.enabled: true`` under ``config:``. The panel
works without it.

You also need to be an admin:

- **With a login roster**, the admins are the logins whose tier sets
  ``web.config_panel.enabled``. In the ``demo`` preset that is ``carol``
  (:doc:`/how-to/web-terminal/multi-user/tiers`).
- **Without a roster**, you are the admin while ``deployment.bind_address`` and
  ``web_terminal.host`` are both loopback addresses, which is the default. A
  deployment published on the network has no admin until a roster names one.

The panel shows everyone else who the admins are, or why there is none.

Create one
==========

The example corrects the vertical orbit of the ``demo`` preset's storage ring
on the virtual accelerator: one corrector is the knob, and the RMS of the beam
position monitors is the goal.

#. In the OPTIMIZER panel's toolbar, click **Environments**, then
   **New environment**. While there is no environment yet, the panel's start
   screen offers the same button.

#. Pick the **Control target** to check the channels on: **Virtual**,
   **Rehearsal** or **Live**. Pick **Virtual** here. The choice is for the
   checks only. The environment can be run on any target.

#. Enter a **Name**, such as ``vertical_orbit``. Use letters, digits, ``-`` and
   ``_``.

#. Under **Knobs**, enter the setpoint channel ``SR:MAG:VCM:01:CURRENT:SP``. The
   form shows its present value and its limits (see `What the limits say`_).

   Then set the range with **From** and **To**, and the **Step**. The form
   offers a small range round the present value. It is a starting point, so
   check it against what the magnet and the beam allow. A run tries only values
   on the grid that the step makes. It starts only while the present setpoint is
   inside the range it searches.

   **Add knob** adds another one.

#. Under **Measurements**, enter the **Name** ``orbit_rms_y`` and set **Reads**
   to **RMS**. Enter the channel ``SR:DIAG:BPM:{01..72}:POSITION:Y``, which
   stands for all 72 monitors. For a single channel, keep **One channel**.

#. Under **Goal**, pick the **Measurement** and the **Direction**, here
   **Minimise**.

#. Click **Save**.

The environment is ready at once, without a restart. Others see it the next time
they open **Environments** or set up a run. To use it, click **New run**, or ask
the agent to draft a run on it.

If Save is refused, the form marks each field and says why. A range that goes
beyond the channel's limits is refused with the range and the limits in the
message. The panel never changes a range you typed. A channel that does not
answer does not stop the save: the panel names it, because it may exist on
another target.

.. _optimizer-channel-limits:

What the limits say
===================

Limits belong to a channel on a control target. The form shows them for each
knob. The set-up of a run and the review before **Start run** show them again.

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - The panel shows
     - What it means
   * - **limits known**
     - The knob's range has to stay inside the limits shown. A limit on one side
       only holds on that side. If there is a **largest step per write**, a run
       may not search a range wider than that step.
   * - **no known limits**
     - The deployment allows the write, but knows no limits for the channel. The
       range you type is then the only bound on the value.
   * - **writes refused**
     - No run can set this channel on this target. The panel gives the reason:
       for example the limits mark it not writable, or do not list it and
       ``control_system.limits_checking.mode`` is not ``optional``.
   * - **no numeric limits**
     - The limits list the channel without a low or high limit, so it cannot be
       a knob. A largest step alone is not enough.
   * - **limits cannot be read**
     - Writes are refused until they can. Correct the limits file or its
       setting.
   * - **read only here**
     - The channel is a measurement. Limits do not apply.

Where no largest step is known, the panel says **One write may cross the whole
range.** The optimizer does not approach a point in small steps, so choose a
range that the machine can take in one move.

The limits are the records of ``facility/limits.yaml``
(:doc:`/how-to/describe-your-facility`). A person who approves the run's writes
sees the limits of each channel too.

A draft with a knob that the limits refuse is refused with the reason. The
limits are checked again when the run starts. If they now refuse a knob, or the
machine does not answer, the start is refused with every reason, and nothing is
written. A run that only reads is not held to the limits.

Change, copy or delete one
==========================

**Environments** lists them all and says where each comes from. The buttons are
there for admins only.

- **Change** and **Delete** work on environments made in the panel. **Copy**
  works on any that can be used, so it is the way to change one that comes from
  a file or a plugin. The panel says what a copy of a plugin leaves out.
- **After a change, drafts have to be reviewed again.** A draft made before it
  cannot be started. Open **Edit draft**, save it and review it. A run in
  progress finishes with the environment it started with.
- **Delete** is refused while a run on the environment is running or paused.
  Past results stay readable. A new environment with the same name does not take
  over the old one's history.
- An entry marked **Cannot be used** gives the reason, such as a name that a file
  uses too. The other environments keep working.

The agent can list environments and draft runs on them. It cannot create, change
or delete one, not even in an admin's session.

The environments are files in ``var/state/optimizer/environments/`` in the
deployment. ``record.jsonl`` beside them keeps who created, changed or deleted
what, and when. Include the directory in your backups.

When to use a file instead
==========================

The form makes simple environments. An environment file, kept in the deployment
repository, can state more. Use one when:

- **The readback is a channel of its own.** A knob made in the form is read back
  on its setpoint channel, so a run does not notice a power supply that did not
  follow. A file names a ``readback`` channel, and the run waits for it.
- **The machine needs time to settle.** With an environment made in the form,
  the measurement is read as soon as the readback agrees. A file can add a wait
  after each write with ``settle_seconds``.
- **You want presets**, named run setups to start from.

A copy of a file keeps all three, and the form can then change its channels and
ranges. :ref:`profile-optimizer` says how a deployment names its files.

.. seealso::

   :ref:`web-terminal-approve-program`
      Approve the writes of a run.

   :ref:`profile-optimizer`
      The optimizer's settings, and what its write rules cover.
