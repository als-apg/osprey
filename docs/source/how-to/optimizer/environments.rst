.. _how-to-optimizer-environments:

===============================
Create an Optimizer Environment
===============================

An **environment** says what a run of the :ref:`optimizer <how-to-optimizer>`
may use: the **knobs**, each with a range and a step, and the **measurements**,
one of which is the goal. A run needs an environment. An admin creates environments in the OPTIMIZER panel. Everyone who
has the panel can use them, and so can the agent.

Creating an environment writes nothing to the machine. A run writes only after
a person starts it, and only under a :ref:`write authorization
<web-terminal-approve-program>`.

Before you start
================

The deployment needs :ref:`the optimizer and its panel <how-to-optimizer-enable>`.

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

   If the machine cannot take the whole range in one move, set
   `The largest change per write`_ too.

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
message. The panel never changes a range you typed. An environment whose
measurements together name more than 10,000 channels is refused. A channel that does not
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
       only holds on that side.
   * - **no known limits**
     - The deployment allows the write, but knows no limits for the channel. The
       range you type is then the only bound on the value.
   * - **writes refused**
     - No run can set this channel on this target. The panel gives the reason:
       for example the limits mark it not writable, or do not list it and
       ``control_system.limits_checking.mode`` is not ``optional``.
   * - **no numeric limits**
     - The limits list the channel without a low or high limit, so it cannot be
       a knob. A largest change per write alone is not enough.
   * - **limits cannot be read**
     - Writes are refused until they can. Correct the limits file or its
       setting.
   * - **read only here**
     - The channel is a measurement. Limits do not apply.

The limits are the records of ``facility/limits.yaml``
(:doc:`/how-to/describe-your-facility`). A person who approves the run's writes
sees the limits of each channel too.

A draft with a knob that the limits refuse is refused with the reason. The
limits are checked again when the run starts. If they now refuse a knob, or the
machine does not answer, the start is refused with every reason, and nothing is
written. A run that only reads is not held to the limits.

.. _optimizer-largest-change:

The largest change per write
============================

A large jump of a setpoint can trip a power supply or disturb the beam. Without
a largest change per write, a run sends a knob to each new point in one write,
however far away it is. With one, the optimizer takes as many writes as it needs.
It reads the setpoints before each write and waits for the readbacks to agree
after it. The values on the way lie inside the range the run searches, but not on
the grid of the step, and nothing is measured there. All knobs that have a largest
change arrive together; a knob without one goes to its new value at once.

This bounds the size of each write, not how fast they follow each other.

The value can come from two places, and the smaller one applies:

- **The environment.** In the form, open **Largest change per write** under the
  knob and fill in **In the environment**. In a file, it is the knob's
  ``max_step``:

  .. code-block:: yaml

     variables:
       SR:MAG:VCM:01:CURRENT:SP:
         readback: SR:MAG:VCM:01:CURRENT:RB
         min: -1.0
         max: 1.0
         step_size: 0.01
         max_step: 0.1
         readback_tolerance: 0.02

  Only the optimizer keeps to this value. Another program, or a person who sets
  the same channel, is not held to it.
- **The channel limits**, as ``max_step`` in the channel's record. The connector
  refuses a larger change from anyone who writes through it.

Where neither gives a value, the panel says **One write may cross the whole
range.** Choose a range that the machine can take in one move.

What to know before you set one:

- **The readback decides when the next write goes out.** It has to come within
  the knob's ``readback_tolerance``, one step unless a file says otherwise. Keep it
  well below the largest change, or the next write does not wait for the power
  supply to move. A knob made in the form is read back on its setpoint channel, so
  it never waits for the supply: `use a file <When to use a file instead_>`_ for that.
- **The run makes more writes.** The review shows the most it may need. One
  approval can cover only so many, and fewer the more knobs the run has. A draft
  that needs more is refused with both numbers: run fewer evaluations, or narrow
  the ranges.
- **The run takes longer.** Its approval expires after eight hours. The run then
  ends, and the knobs may be between two points.
- **A change in the limits needs a new review.** If the largest change is no
  longer the one the draft shows, the start is refused. Open **Edit draft**, save
  it and review it.
- **Plugins move a knob in one write.** On an environment from a plugin, a run
  may not search a range wider than the largest change the plugin states for the
  knob.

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
  with ``settle_seconds``. The run waits once at each point, before it measures,
  and not after the writes on the way there.
- **You want presets**, named run setups to start from.

A copy of a file keeps all three, and the form can then change its channels and
ranges. :ref:`profile-optimizer` says how a deployment names its files.

.. seealso::

   :doc:`index`
      Run an optimization on an environment, from draft to result.

   :ref:`web-terminal-approve-program`
      Approve the writes of a run.

   :ref:`profile-optimizer`
      The optimizer's settings, and what its write rules cover.
