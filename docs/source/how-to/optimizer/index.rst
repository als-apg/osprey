.. _how-to-optimizer:

=========
Optimizer
=========

Machine tuning is the search for the setpoints at which the beam meets a
target: after a start-up, after a fault, or when performance has drifted. An
online optimizer does this search well once it is set up. Setting it up is the
slow part: deciding what to tune, over which ranges, against which measurement
and with which algorithm takes time and expert judgment.

The optimizer divides that work:

- **You or the agent compose the run.** A run names the variables it may set,
  which the panel calls **knobs**, the range of each, the objective, and any
  constraint that must hold.
- **A person approves it.** You review the plan and approve its writes before
  the machine moves.
- **The optimizer carries it out.** Built on `Xopt
  <https://xopt.xopt.org>`_, it writes a point, reads the objective and
  chooses the next point, inside the approved ranges and for the number of
  evaluations you set.

Every write of a run goes through the control-system connector, so the channel
limits and your write tier apply to it as to any other write.

The optimizer knows only the measurements you give it. It does not notice a
side effect that none of them shows, so a constraint is the way to tell it
what must not get worse.

A run goes through these steps:

.. raw:: html
   :file: ../../_diagrams/optimizer-run.html

The agent can prepare a run, but a person starts it.

.. _how-to-optimizer-enable:

Turn it on
==========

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

A run also needs an **environment**: the list of knobs and measurements it may
use. An admin makes one in the panel (:doc:`environments`).

Run one
=======

The example runs the ``vertical_orbit`` environment from :doc:`environments` on
the virtual accelerator of the ``demo`` preset. It has one corrector as its
knob, and its goal is a low RMS of the vertical orbit. Create it first.

Set up the draft
----------------

A draft holds everything a run will do. Saving it writes nothing to the machine.

#. In the OPTIMIZER panel, click **New run**.

#. Under **Goal**, pick the **Environment** ``vertical_orbit`` and the
   **Control target** **Virtual**. The panel never picks a target for you.
   **Rehearsal** writes to the rehearsal stand-in, and **Live** writes to the
   accelerator itself.

   **Objective** and **Direction** come from the environment. Under **Must
   hold** you can add a constraint: a measurement that has to stay above or
   below a value. A point that breaks it does not count as a best point.

#. Under **Knobs**, every knob of the environment is in the run. Switch off the
   ones you want left alone. Open a knob to narrow its range with **From** and
   **To**, or to change its **Step**. The range has to include the present
   setpoint, or the run will not start. The panel shows what
   :ref:`the channel limits allow <optimizer-channel-limits>` for each knob, and
   its :ref:`largest change per write <optimizer-largest-change>`.

#. Open **Search** and set the **Method** to **Bayesian (EI)**, which picks
   each point from the readings so far. The default, **Random search**, does
   not learn from them. Keep 20 **Iterations**. With one knob, the panel then
   counts 22 evaluations: 2 initial samples and 20 iterations.

#. Open **When it ends** and choose what the run leaves on the machine when it
   completes:

   .. list-table::
      :header-rows: 1
      :widths: 24 76

      * - Choice
        - At the end
      * - **Apply best**
        - The knobs are set to the best point found. This is the default.
      * - **Restore start**
        - The knobs are set back to where they started. Choose it to learn
          something without changing the machine for good.
      * - **Hold last**
        - The knobs stay at the last point tried.

#. Click **Save draft**. If the draft is refused, the panel gives the reasons.

Review and start
----------------

The review shows the draft as it is stored: what the run does to the machine,
each knob with its range and present value, its largest change per write if it
has one, the most writes the run may need, and the limits on that target. A run
on **Live** is marked **Real machine**.

Read the ranges first, because the run may write any value inside them. **Edit
draft** goes back to the set-up. When the draft is right, click **Start run**.

If the draft changed after you were shown it, **Start run** is held until you
confirm **I have looked at the new version**. An unstarted draft is kept for 10
minutes after its last save. Only one run can be under way at a time.

Approve the writes
------------------

The run now asks for a :ref:`write authorization <web-terminal-approve-program>`:
these channels, inside these ranges, this many writes. The example asks for 23
writes, one for each evaluation and one to apply the best point.

With a largest change per write, each of these moves may take several writes,
and the request names the most the run may need. If the range is ten times the
largest change, the example asks for 276. The run usually makes fewer.

Click **Review write request** in the panel, check the request in the web
terminal's dialog, and click **Approve**. The approval covers every write of the
run, so you are not asked again. If you click **Decline**, the run ends and
nothing is written. The run also ends if nobody answers within 15 minutes.

If your write switch for the target is at *allowed*, the run does not ask.
**Start run** is then the last click before the machine moves.

Watch, pause or cancel
----------------------

The first evaluation writes the setpoints as found, each moved to the nearest
point on its grid. The panel then draws the goal at each evaluation, with the
best so far, the value before the run and where each knob is.

- **Pause** lets a step under way finish. If the initial samples are not done,
  the run takes the rest of them first. **Resume** carries on.
- **Cancel run** asks once more, then stops the run, also on the way between two
  points.

.. warning::

   A run that is cancelled or fails does not put anything back, whatever you
   chose under **When it ends**. The machine keeps the last setpoints written,
   which can lie between two points.

Read the result
---------------

When the run ends, the panel says how it ended and what it left on the machine.
**Objective**, **Knobs** and **Evaluations** show the same run as a chart, as
the start, best and end value of each knob, and as a table. **Compare with…**
draws an earlier run with the same environment and objective behind this one.

If a run with a largest change per write stopped on the way to a point, the panel
gives the last value written to each knob, and says so where a write may or may
not have landed. If it says **Check the machine**, it does not know where the run
left the knobs.

**Run again** makes a new draft from the same settings and starts nothing. Past
runs stay in the list on the left. Right-click one for **Download data** and
**Remove from history**, which only takes the run off your list.

Put the machine back
====================

The panel has no button that restores an ended run. If you know beforehand that
you want the starting values back, choose **Restore start**.

After any other end, read the starting values in the run's **Knobs** view, or
ask the agent, which can show what a restore would write. Then set them as you
would any other setpoint. The largest change per write of an environment does not
hold there, so go in small steps yourself where the machine needs it.

The optimizer service can also write the starting values back, for a program that
has its token (:ref:`profile-optimizer`). A knob with a largest change per write
then goes back in several writes. The value used is the smaller of the one in the
environment the run had and the one in the channel limits as they are now. Do not
start a run while a program sets knobs this way: the optimizer does not refuse it.

Let the agent prepare a run
===========================

Ask in plain words, for example "Draft an optimizer run on vertical_orbit that
lowers the orbit RMS, with 20 iterations." The agent drafts for the control
target of your session, so check the target first. The draft appears in the
panel, where you review and start it as above.

The agent can also report on a run and read past results. It asks for your
approval before it pauses or cancels a run. It cannot start, resume or restore
one.

.. seealso::

   :doc:`environments`
      Choose the knobs, ranges and measurements that runs may use.

   :ref:`web-terminal-approve-program`
      What a write request shows, and how to revoke one you approved.

   :ref:`profile-optimizer`
      The optimizer's settings, and what its write rules cover.

   `Unlocking Agentic AI for Autonomous Accelerator Tuning and Complex Task Orchestration <https://arxiv.org/abs/2612.12438>`_
      The approach behind this page, demonstrated at three accelerator
      facilities (Martino, Zhang et al., 2026).

.. toctree::
   :hidden:

   environments
