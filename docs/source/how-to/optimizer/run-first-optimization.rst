.. _optimizer-first-run:

===========================
Run Your First Optimization
===========================

In this tutorial, you ask the agent for a draft, you review and start it, and
you follow the run to its end. The run changes one corrector of the Virtual
Accelerator to make the horizontal orbit RMS lower. All writes go to the
simulator, so no real hardware moves.

.. dropdown:: What You'll Learn
   :color: primary
   :icon: book

   - How to ask the agent for a draft of a run
   - What to check on the review before you start a run
   - How to approve the write request of a run
   - How to follow a run to its outcome, and how to stop it

   **Prerequisites:** the demo project (:doc:`/getting-started/demo`) with its
   containers up (``osprey up``). The optimizer service runs in these
   containers. You also need a login that has the **OPTIMIZER** tab, for
   example the single-user web terminal of the demo.

Step 1: Ask
===========

To open the web terminal, run ``osprey web`` in the project directory. In the
chat, ask for a draft:

.. code-block:: text

   Draft an optimizer run that lowers the horizontal orbit RMS. Use only
   horizontal corrector 01, within 1 A of its value now. Do not start the run.

The agent reads the environment **Horizontal orbit**, makes a draft and reads
it back. It tells you the job id and each value of the draft. Then it opens
the **OPTIMIZER** tab, or it tells you that the draft is in that tab. The
draft is for the control target of your session, which is the Virtual
Accelerator in the demo project. A draft writes nothing to the machine. The
optimizer service only reads the corrector to make the search window.

Step 2: Review
==============

The **OPTIMIZER** tab shows the review of the draft, and the status chip in
the toolbar reads *Ready to start*. In the inspector on the right, under
**Review and start**, a table gives the stored values. Check each row:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Row
     - What you see
   * - **Machine**
     - *Virtual*, the Virtual Accelerator.
   * - **Environment**
     - *Horizontal orbit*, then the preset if the agent used one.
   * - **Objective**
     - *Minimise Horizontal orbit RMS*.
   * - **Knob**
     - *Horizontal corrector 01*, with *step 0.01*. Its search window goes
       from 1 A below the value now to 1 A above it.
   * - **Method**
     - *Bayesian (UCB)* with the preset ``gentle``.
   * - **Evaluations**
     - 17 with the preset ``gentle``: 2 first tries, then 15 guided ones.
   * - **At the end**
     - *Apply best*: at the end, the run sets the knob to its best point.

.. SCREENSHOT: The OPTIMIZER tab on the review of the Horizontal orbit draft, with the summary table in the inspector and the knob bar on the stage.

On the stage, the sentence under **What this run does to the machine** names
the knobs, the evaluations, the objective and the end action. In the knob
table below it, the knob has a bar. The track of the bar is the safe range,
-12 to 12 A. The band on the track is the search window, and the mark *now*
shows the value now.

Above the buttons of the inspector, a line tells you how long the service
keeps the draft. An example is *This draft is kept for 8 more minutes.* The
service keeps a draft that is not started for 10 minutes after its last save.
Start the run before this time ends.

To change the draft, click **Edit draft**. Make the change in the set-up, then
click **Save draft**. You can also ask the agent for the change. When the
draft changes while it is on screen, the chip reads *Draft changed*. Read the
values again, then set the switch **I have looked at the new version**.
**Start run** stays disabled until you do this.

Step 3: Start
=============

.. warning::

   When you cancel a run, or when a run fails, the run restores nothing. The
   machine keeps the last point that the run wrote. Read
   `If you need to stop`_ before you start.

Click **Start run**, at the bottom of the inspector or in the toolbar. Only a
person can start a run. The agent cannot start it. **Start run** starts the
revision of the draft that is on screen. The line above the buttons starts
with *Starts revision* and gives the first 8 characters of that revision. If
the draft changes before Start gets to the service, nothing starts.

Step 4: Approve the write request
=================================

Before its first write, the run must hold a write authorization. The next
screen depends on your write switch for the Virtual Accelerator:

- At *allowed*, the run gets its write authorization at once and starts to
  write. Go to Step 5.
- At *off* or *asked*, the run sends a write request and waits. Nothing is
  written before you approve the request.

While the run waits, the chip reads *Waiting for approval*. The stage shows
the card **Write approval needed**, and the sentence at the top starts with
*Waiting for*. The machine is as it was before the run.

.. SCREENSHOT: The run page while it waits, with the card Write approval needed and the button Review write request.

To approve the request:

#. Click **Review write request** on the run page. The **Write requests**
   dialog of the web terminal opens on the request. This button approves
   nothing.
#. Check the **Channel** and its **Range**. The only channel is
   ``SR:MAG:HCM:01:CURRENT:SP``, and its range is the search window.
#. Check **Steps**, the number of writes. For 17 evaluations and **Apply
   best**, it reads *18 write calls, each one step*. This is one write for
   each evaluation and one write for the end action.
#. Click **Approve**.

Your approval covers each write of this run inside these bounds. The run does
not ask again for each write. The run waits 15 minutes for an answer. After
this time, it ends and withdraws its request, and it writes nothing.
:ref:`web-terminal-approve-program` tells you more about the dialog.

Step 5: Watch the run
=====================

The chip reads *Running*, with the number of evaluations done and the total.
At the top of the run page, a sentence names the evaluation in progress. The
line under it tells you how the run picks the point. For the first
evaluation, it reads *First try: the setpoints as found.* The other first
tries use random points inside the search window. After them, the method
picks each point from the values that the run read before.

The chart shows the objective at each evaluation. Each evaluation is a dot.
The step line is the best so far, and the dashed line is the value before the
run. A shaded band marks the first tries. This tutorial gives no values,
because they depend on the simulator.

.. SCREENSHOT: The run page of a run in progress, with the chart, the facts strip and the knob card in the inspector.

A strip under the sentence gives **Best so far**, **From before**, **Left**
and **Evaluations**. **From before** compares the best so far with the value
before the run. **Left**, the estimated time that is left, shows after 3
evaluations.

In the inspector, the card of the knob gives its last recorded value and its
change from the start. Its bar shows the search window, with marks for the
start, the best so far and the last value recorded. The knob can already be at
the next point, because the run writes each point before it records it.

Step 6: Read the outcome
========================

After the last evaluation, the run applies the best point and ends. The chip
reads *Completed*. The banner at the top of the stage starts with
*Completed.* Then it tells you what the run left on the machine:

*The best point (evaluation <n>) was applied at the end.*

In the inspector, under **Outcome**, the objective card gives the value before
the run, the best value, the change and the evaluation of the best. Use
**Show** to select the view: **Objective**, **Knobs** or **Evaluations**.
**Knobs** shows each knob in its range, with its start, its best point and
its last point. **Evaluations** gives one row for each evaluation. The runs
list on the left also shows the run under **Past runs**.

.. SCREENSHOT: The outcome of the completed run, with the banner, the objective card and the Knobs view.

If you need to stop
===================

The run page has two controls, **Pause** and **Cancel run**.

- **Pause** stops the run until you click **Resume**. An evaluation in
  progress finishes first. During the first tries, the run can still write
  the first tries that are left.
- **Cancel run** asks for a confirmation. Click **Cancel the run** in the
  confirmation to end the run. While the run waits for approval, the
  confirmation reads *Withdraw the write request?* and nothing is written.

A cancelled or failed run restores nothing. The machine keeps the last point
that the run wrote. The end action, for example **Apply best**, runs only when
the run completes. The **Knobs** view of the outcome shows the start value of
each knob.

Try next
========

- On the outcome, click **Run again**. The tab makes a new draft with the same
  values and shows its review. Nothing starts. Do Steps 2 to 6 again.

- Ask for a run on the **Vertical orbit** environment, with three knobs:

  .. code-block:: text

     Draft a run that lowers the vertical orbit RMS with vertical correctors
     01 to 03, each within 1 A of its value now. Do not start the run.

  The write request then names three channels.

- After two runs with the same objective, compare them. Under the chart of an
  ended run, select the other run in **Compare with…**.

:ref:`optimizer-tab` describes each screen of the tab. :ref:`optimizer-set-up`
tells you how to add the environments of your facility.

.. dropdown:: What happened behind the scenes
   :color: info
   :icon: gear

   - The draft is stored on the optimizer service, and the **OPTIMIZER** tab
     shows that draft. Each save gives the draft a new revision.
   - The agent has no launch token. Its tools can make and change drafts, and
     pause or cancel a run after you approve the tool call. They cannot start,
     resume or restore a run.
   - **Start run** sends the revision that you saw. The service starts the
     draft only when its stored revision is the same.
   - One write authorization names the channels, a range for each channel, a
     number of writes and an expiry. No write of the run can go outside it.
   - Each write goes through the connector of the control target. The
     connector checks the target and the limits database again on each write.

.. dropdown:: First-run hiccups
   :color: info
   :icon: question

   **You cannot find the OPTIMIZER tab.**
      A read-only login does not have the tab. The tab also needs the
      optimizer containers, and ``osprey web`` alone does not start them. Run
      ``osprey up`` in the project directory.

   **The tab cannot get to the optimizer service.**
      The chip reads *Service unreachable*, and a banner under the toolbar
      gives the error. Run ``osprey status`` and look at the containers. If
      the optimizer containers are not up, run ``osprey up``.

   **The draft is no longer kept.**
      The review shows *This draft is no longer kept. Set it up again.* Click
      **Set it up again**, then click **Save draft**. You can also ask the
      agent for a new draft.

   **The write request waits, and nobody approves it.**
      The request goes to the login that owns the run. In its web terminal,
      click *1 write request waiting · Review* in the sidebar. After 15
      minutes, the run ends and writes nothing.

   **Start is refused because a run is in progress.**
      The review shows *Not started. A job is already running. Cancel it or
      wait for completion.* Only one run can be in progress. Wait until it
      ends, or cancel it. Then start your draft again.

   **The session names no account.**
      The chip reads *No account*. A warning above **Start run** says that the
      writes of the run can be refused. On a single-user deployment, keep
      ``deployment.bind_address`` on loopback, give
      ``deployment.host_identity`` a lowercase name, and rebuild.

.. seealso::

   :ref:`optimizer-tab`
      Each screen of the OPTIMIZER tab, and what each control does.

   :ref:`optimizer-set-up`
      Turn on the optimizer, and write the environments of your facility.
