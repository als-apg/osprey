.. _optimizer-tab:

=================
The OPTIMIZER Tab
=================

The **OPTIMIZER** tab of the web terminal shows the drafts, the runs and the
past runs of the optimizer. In the tab you review a draft, start it, follow
the run and read its outcome. You can also set up a draft yourself or edit a
draft that the agent made.

Only a person starts a run. The agent can draft a run, and it can pause or
cancel a run after it asks you. It cannot start or resume a run. For a first
run from start to end, see :ref:`optimizer-first-run`.

How a run goes
==============

When there is no draft and no run, the inspector shows the guide **How a run
works**. It has five stages:

#. **Draft.** The agent drafts a run in the chat, or you set one up in the
   tab. A draft writes nothing.
#. **Review and start.** You read the stored values and click **Start run**.
   Only a person starts a run.
#. **Write approval.** The run asks for one bounded write request: these
   knobs, these ranges, this many writes. If the write switch of its owner
   does not allow it, the owner approves the request first.
#. **Run.** Each evaluation writes the knobs, lets the machine settle and
   reads the objective. You can pause or cancel.
#. **End.** The end action runs, for example **Apply best**. If the run is
   cancelled or fails, nothing is restored: the machine keeps the last point
   written.

The parts of the tab
====================

The tab has a toolbar and three columns: the runs list at the left, the
stage in the middle and the inspector at the right. The stage shows the
draft or the run. The inspector shows the values of the draft or the run,
and the button for the next step.

.. figure:: /_static/screenshots/optimizer_review_light.png
   :class: only-light
   :figclass: only-light
   :width: 100%
   :alt: The OPTIMIZER tab with a draft in review: the runs list, the stage with the knob table of three knobs, and the inspector with the summary

.. figure:: /_static/screenshots/optimizer_review_dark.png
   :class: only-dark
   :figclass: only-dark
   :width: 100%
   :alt: The OPTIMIZER tab with a draft in review: the runs list, the stage with the knob table of three knobs, and the inspector with the summary

A draft for three vertical correctors on the **Virtual** control target, in
review. Captured with OSPREY |captured_optimizer_review|.

The runs list has these parts:

- **Now**: the current draft or the active run, with a state word such as
  *ready*, *changed*, *waiting*, *running* or *paused*. With no row, it reads
  *No draft, nothing running.*
- **Other open jobs**: the other drafts and runs that the service keeps.
- **Past runs**: the runs that the service stored when they ended, newest
  first, under day titles such as *Today*.
- **Filter runs**: a filter for the past runs, by objective, environment,
  start time or job id.
- **New run**: opens an empty set-up form.

A draft that the agent makes in the chat comes into the tab by itself. It
does not take the stage from an active run or from an open set-up form. In
these two cases, it shows only in the runs list.

The toolbar has these items:

- The control-target chip: **Virtual**, **Rehearsal** or **Live**. Hover
  over it to see where the writes go. The tab never selects a control target
  for you.
- The environment. Hover over it to see its description.
- The status chip, for example *Ready to start* or *Running · <done> of
  <total>*. Click it to see what the state means, with the job id, the
  revision and the write approval.
- **Past runs**: opens the table of all past runs.
- The main button for the next step: **New run**, **Save draft**, **Start
  run** or **Run again**. During a run there is no main button.

Before the service answers, the status chip reads *connecting…*. When the
service does not answer, the chip reads *Service unreachable* and a banner
under the toolbar shows the error.

In a tile that is 1040 px wide or less, the runs list opens over the stage
and the inspector is a drawer. An edge tab at the right opens the drawer. Its
label tells what the drawer holds, for example **Review**, **Approval**,
**Run** or **Outcome**. A dot on the edge tab tells you that the drawer needs
your attention. On a run page the drawer opens below the run header, so
**Pause** and **Cancel run** stay visible. Press Escape to close the drawer.

.. _optimizer-review:

Review a draft
==============

A draft shows its review after the agent or you save it. The inspector has
the title **Review and start**. Read the inspector and the stage before you
start the run.

The summary
-----------

The inspector starts with a summary of the stored draft, row by row:

- **Machine**: the control target, and *Read only* when the run can only
  read.
- **Environment**: the environment, and the preset when the draft names one.
- **Objective**: the direction, **Minimise** or **Maximise**, and the
  objective.
- **Knob** or **Knobs**: one row for each knob, with its search window and
  its step.
- **Method**: the method, and the model file when the draft names one.
- **Evaluations**: the evaluations that the run plans, and how many of them
  are first tries.
- **At the end**: the end action. Hover over it to see what it does.
- **Must hold**: one line for each constraint, when the draft has one.

A row can carry a flag. A row with an error flag shows as an error.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Flag
     - What it means
   * - *The real machine.*
     - The control target is **Live**: the run writes to the accelerator.
   * - *Required to start.*
     - The draft names no control target. The service refuses Start.
   * - *Every write is refused.*
     - The draft is read only. The run reads the machine but writes nothing.
   * - *Required.*
     - The draft names no objective.
   * - *Not verified: the environment is not read.*
     - The tab could not read the environment to check the direction.
   * - *Differs from the observable's own direction (<direction>).*
     - The draft sets the opposite direction. Make sure that this is
       correct.
   * - *Fixed channels unknown: the model is not listed.*
     - The tab cannot show which channels the model file holds fixed.
   * - *The window or the step is not resolved.*
     - The knob has no search window or no step.
   * - *The service adjusted this window when it stored the draft (to the
       safe range or the step grid).*
     - The service changed the search window that was saved.

Under the summary, open the folder **All stored values** to see every stored
value. A flag that belongs to no row shows on the title of this folder.
Under **When it ends**, the row **If cancelled or failed** always reads
*Keeps the last point written*.

The stage
---------

The stage has the title **What this run does to the machine**. One sentence
under it tells which knobs the run writes, on which control target and for
how many evaluations. It also tells which objective the run reads and what
occurs at the end. With the **Live** control target, an error banner starts
with *Real machine.*

The objective card shows **Objective**, **Now** with the current value,
**Goal** with the direction, and **Must hold**. The knob table
**Knobs · <n>** shows each knob with a knob bar, its search window, its step
and its current value.

How long a draft is kept
------------------------

The service keeps a draft that nobody started for 10 minutes after its last
save. A save starts the 10 minutes again, but a read does not. The foot of
the inspector shows *This draft is kept for <n> more minute(s).* After the
10 minutes, **Start run** is held and the stage shows **Set it up again**.
Click it to open the draft in the set-up form, then save it again.

A draft that changed
--------------------

When a draft on your screen gets another revision, the status chip reads
*Draft changed*. This occurs also after your own save. **Start run** is held
with *Review the changed draft first.* To continue, do these steps:

#. Read the summary and the stage again.
#. Set the switch **I have looked at the new version**.

The notice then reads *Reviewed. Start runs exactly what is shown below.*
When a different draft takes the place of the draft on screen, the same
switch is necessary.

A session with no account
-------------------------

When the browser session names no account, the status chip reads *No
account*. Its sentence reads *This session names no account, so the write
request may be refused. Start stays available.* A message above **Start
run** tells you how to correct the session.

Read a knob bar
===============

A knob bar draws one knob. In the review, the set-up form and the outcome,
the track is the safe range and the band on it is the search window. On the
run page, the track is the search window, or the range that the write
request allows. The marks are:

- **now**: the current value, in the review and the set-up form.
- **start**: the value when the run started.
- **best so far**: the value at the best evaluation so far, on the run page.
  The outcome calls it **best**.
- **last evaluation recorded**: the value at the last evaluation that the
  run recorded, on the run page.
- **final**: the value that the run left, in the **Knobs** view of the
  outcome.

When the window, the marks and the history use less than a quarter of the
range, the bar shows only that part. A break mark is then at each cut end. A
line under the bar gives the full range: *Shown <lo> to <hi> <units> of the
safe range <LO> to <HI> <units>*. On the run page, the line names the search
window. During one run or one set-up, the part shown can become wider but
not narrower.

Above the track, small bars show where the setpoint of the knob was in the
last 30 days. Hover over them to see the lowest and the highest setpoint.
Two notes can show under a bar:

- *The range goes beyond the values of the last 30 days*: the search window
  goes past these values.
- *The value now is outside the range*: the knob is outside its search
  window. The service refuses Start in this condition.

When no knob has a history, one note tells why: *The setpoint history of the
last 30 days is not shown: <reason>.* For example, the archive of the
deployment has no history of this control target, or it could not be read.

.. figure:: /_static/screenshots/optimizer_knob_bar_light.png
   :class: only-light
   :figclass: only-light
   :width: 100%
   :alt: A knob row in the review: a knob bar that shows -3 to 1.5 A with a break mark at each cut end, the 30-day histogram above the track, and the line Shown -3 to 1.5 A of the safe range -12 to 12 A

.. figure:: /_static/screenshots/optimizer_knob_bar_dark.png
   :class: only-dark
   :figclass: only-dark
   :width: 100%
   :alt: A knob row in the review: a knob bar that shows -3 to 1.5 A with a break mark at each cut end, the 30-day histogram above the track, and the line Shown -3 to 1.5 A of the safe range -12 to 12 A

The window, the mark and the history of vertical corrector 01 use less than a
quarter of its safe range, so the bar shows only that part. Captured with
OSPREY |captured_optimizer_knob_bar|.

.. _optimizer-set-up-form:

Set up or edit a draft
======================

The set-up form opens in the inspector with the title **Set up the run**:

- **New run** opens an empty form, with no environment and no control
  target.
- **Edit draft**, in the review, opens the stored draft while the service
  keeps it.
- **Run again** opens the form only when the service refuses the values of
  the past run. **Set it up again** opens a draft that is no longer kept.

The stage shows the draft as the review shows it. Click **Read again** to
read the current values of the knobs again.

.. figure:: /_static/screenshots/optimizer_setup_knobs_light.png
   :class: only-light
   :figclass: only-light
   :width: 100%
   :alt: The set-up form with the Goal and Knobs folders open and the window of Vertical corrector 01 open, and the stage beside it

.. figure:: /_static/screenshots/optimizer_setup_knobs_dark.png
   :class: only-dark
   :figclass: only-dark
   :width: 100%
   :alt: The set-up form with the Goal and Knobs folders open and the window of Vertical corrector 01 open, and the stage beside it

**Edit draft** opened the stored draft in the set-up form. The fields
**From**, **To** and **Step** set the window of the open knob. Captured with
OSPREY |captured_optimizer_setup_knobs|.

The fields
----------

The form has four folders. **Goal** holds the environment, the control
target and the objective. **Knobs** holds the presets and the knobs.
**Search** holds the method and the counts. **When it ends** holds the end
action. The title of each folder shows a summary of its values.

.. list-table::
   :header-rows: 1
   :widths: 25 45 30

   * - Field
     - What it sets
     - Default
   * - **Environment**
     - The environment of the run.
     - None.
   * - **Control target**
     - **Virtual**, **Rehearsal** or **Live**.
     - None.
   * - **Objective**
     - The objective.
     - The objective of the preset, or the default of the environment.
   * - **Direction**
     - **Its own (<direction>)**, **Maximise** or **Minimise**.
     - **Its own**.
   * - **Must hold**
     - Constraints on other observables.
     - None.
   * - **From**, **To**, **Step**
     - The search window and the step of one knob.
     - The initial window on the control target, or the safe range.
   * - **Method**
     - The method.
     - The method of the preset, or **Random search**.
   * - **Initial samples**
     - The number of first tries.
     - **auto**.
   * - **Iterations**
     - The evaluations after the first tries.
     - The value of the preset, or 20.
   * - **Model file**, **Method settings**
     - Under **Advanced**: a model file, and more values for the method as a
       JSON object.
     - None.
   * - End action
     - **Apply best**, **Restore start** or **Hold last**.
     - **Apply best**.

With **auto**, a Bayesian method uses one first try more than the number of
knobs, and at least 2. With a model file, it uses 1. Other methods use 1.
One line gives the total: *<N> evaluations: <i> initial, then <k>
iterations.*

**Start from** lists the presets of the environment. Select a preset to fill
the knobs, their windows and steps, the objective, the method and the
iterations from it. :ref:`optimizer-presets` tells how to write a preset.

The list **In this run** shows the knobs of the run, and **Add a knob** shows
the others. Use the switch of a knob to add it or to take it out. **Clear**
takes all knobs out. Open **Window of <knob>** to set **From**, **To** and
**Step**.

Under **Must hold**, click **Add constraint**. Then select an observable,
select **above** or **below**, and type a value. A point that breaks a
constraint does not count as a best point.

.. note::

   **Nelder–Mead**, **Extremum seeking**, **RCDS** and **Bayesian (BAxUS)** do
   not accept constraints. The form does not stop this combination. The run
   then fails after Start, before it asks for a write request.

Save the draft
--------------

Click **Save draft** in the toolbar or at the foot of the inspector. A save
checks the draft and stores it. It writes nothing to the machine. The
service reads the current setpoints on the control target to set the search
windows. The form then closes and the review shows *Draft created. Review
it, then Start.* **Discard** closes the form without a save.

When a save is refused, the form shows *Not saved.* with the reasons, and
each reason shows under its field. The status chip reads *<n> problem(s)*.
The tab gives these reasons:

- *Pick an environment.*, *Pick a control target.*, *Pick an objective.*
- *Select at least one variable.*
- *<knob>: min, max and step are required.*, *<knob>: min exceeds max.*,
  *<knob>: step must be positive.*
- *Iterations must be 0 or more.*, *Initial samples must be 1 or more.*
- *Each constraint needs an observable, a relation and a threshold.*
- *Algorithm params must be a JSON object.*

The service can also refuse a draft with its own reason. For example, it
refuses a search window that is wider than the largest change that the
limits database allows in one write.

When you edit a stored draft, the form tells you *This edits the stored
draft.* Click **Save as a new draft** to save your edits as a second draft.
If the stored draft changes on the service during your edit, the form shows
*The stored draft changed on the service. Saving is held.* Then do one of
these steps:

- Click **Load the new version** to show the stored draft. Your edits are
  lost.
- Click **Keep my edits** to continue. Your next save replaces the stored
  draft.

.. _optimizer-start:

Start a run
===========

There are two **Start run** buttons: one at the foot of the inspector and one
in the toolbar. Both start exactly the stored revision that the review
shows. When the tab holds Start, the reason shows above the buttons:

.. list-table::
   :header-rows: 1
   :widths: 55 45

   * - Reason shown
     - Cause
   * - *No draft to start.*
     - There is no draft on the screen.
   * - *The draft is still loading.*
     - The tab has not read the draft yet.
   * - *The service sent no draft revision; Start cannot name one.*
     - The tab has no revision to send.
   * - *Review the changed draft first.*
     - The draft changed. See `A draft that changed`_.
   * - *Direction unverified: the draft's environment is loading.* or
       *Direction unverified: <error>*
     - The tab has not read the environment yet, or could not read it.
   * - *Starting…*
     - Start was sent.
   * - *This job has ended (<status>). Create a new draft.* or *This job is
       already under way (<status>); Start is only for a new draft.*
     - The draft is already a run.
   * - *This draft is no longer kept. Set it up again.*
     - The 10 minutes ended.

The message for a session with no account does not hold Start. A notice from
the service does not hold Start either. The service can give this notice for
**Extremum seeking**, **Nelder–Mead** and **RCDS**: the method may not move
from the current setpoints.

When Start arrives, the service checks these conditions:

- The revision is the one on your screen. If not, nothing starts and the
  review shows the draft again.
- On **Rehearsal** or **Live**, the environment is reachable on that machine.
- The machine is ready: each knob is inside its search window.
- No other run is active. The service runs one run at a time. Drafts do not
  count, so you can save a draft while a run is active.

When the service refuses, the inspector shows *Not started.* and the reason,
for example *A job is already running. Cancel it or wait for completion.*

.. _optimizer-write-request:

The write request
=================

After Start, the run asks for one write authorization. It names the channel
of each knob, a range for each channel and a number of writes. The number is
one write for each evaluation, plus one for **Apply best** or **Restore
start**. The owner of the run is the account of the session that started
it. The write switch of the owner for the control target decides what
occurs:

- At *allowed*, the run issues its own write authorization and writes at
  once.
- At *off* or *asked*, the run writes a request and waits for approval.
  Nothing is written while it waits.

While the run waits, the status chip reads *Waiting for approval*. The run
header reads *Waiting for <owner> to approve the writes. Nothing has been
written.* The stage shows the card **Write approval needed**. The card tells
who approves, where, and *Once approved, the request allows <n> write(s).*
The inspector shows **What the request covers**: each channel with the range
that the request allows. A banner tells you since when the run waits: *On
hold for approval of its writes since at least <time>.* The time is the
moment at which the tab first saw the request.

.. figure:: /_static/screenshots/optimizer_run_waiting_light.png
   :class: only-light
   :figclass: only-light
   :width: 100%
   :alt: A run that waits for approval: the banner with the button Review write request, the card Write approval needed, and the inspector What the request covers with three channels

.. figure:: /_static/screenshots/optimizer_run_waiting_dark.png
   :class: only-dark
   :figclass: only-dark
   :width: 100%
   :alt: A run that waits for approval: the banner with the button Review write request, the card Write approval needed, and the inspector What the request covers with three channels

The run waits until its owner approves the request for 45 writes. The run has
written nothing. Captured with OSPREY |captured_optimizer_run_waiting|.

When the tab is in a web terminal, the run header shows **Review write
request**. Click it to open the request in the review dialog of the web
terminal. This button approves nothing. Only the owner can approve the
request, in the web terminal of the owner or with ``osprey write-authorization
approve``. :ref:`web-terminal-approve-program` tells how.

A request can end with no write:

- The owner clicks **Decline**. The run ends with *Declined by <login>.
  Nothing has been written; the run ends.*
- You click **Cancel run**. The confirmation reads *Withdraw the write
  request?* Click **Cancel the run** to withdraw it, or **Keep waiting**.
- Nobody approves it in 15 minutes. The run ends with *Nobody approved
  request <id> within <s> s.* The tab does not show the time left. The
  deployment can change this time (:ref:`optimizer-timers`).

During the run, the inspector shows the part **Write approval**. Its rows
are **State**, **Approves** or **Owner**, **Where**, **Approved from**,
**Writes asked** or **Writes allowed**, **Valid until**, and **Request** or
**Authorization**.

.. _optimizer-live-run:

Follow a live run
=================

The run header gives the state in one sentence, for example *Evaluation <n>
of <total>*. The line under it tells how the run picks the point. The first
evaluation reads *First try: the setpoints as found.* During the other first
tries, it reads *First tries: random settings inside the search windows
(<at> of <first>).* Then it reads *<Method> picks each setting from the
readings so far (<k> of <iterations>).*

The switch **Show** selects **Objective** or **Evaluations**. The chart of
**Objective** has the legend *each evaluation*, *best so far* and *before
the run*. A dot shows each evaluation and a step line shows the best value so
far. A dashed line shows the value before the run, and a shaded band marks
the *first tries*. Hover over a point to see *Evaluation <n>* and its value.
**Evaluations** shows a table with **#**, the objective, **Best so far** and
one column for each knob, newest first.

.. figure:: /_static/screenshots/optimizer_run_live_light.png
   :class: only-light
   :figclass: only-light
   :width: 100%
   :alt: A live run at evaluation 22 of 44: the run header, the facts strip, the objective chart and one knob card for each knob in the inspector

.. figure:: /_static/screenshots/optimizer_run_live_dark.png
   :class: only-dark
   :figclass: only-dark
   :width: 100%
   :alt: A live run at evaluation 22 of 44: the run header, the facts strip, the objective chart and one knob card for each knob in the inspector

A run of 44 evaluations at evaluation 22. The tab shows **Left** after it sees
3 evaluations arrive, so it does not show it yet. Captured with OSPREY
|captured_optimizer_run_live|.

The facts strip under the run header shows these values:

- **Best so far**: the best value of the objective. The best point is the
  best evaluation that meets each constraint. **Apply best** writes it.
- **From before**: the change from the value before the run.
- **Left**: *about <n> min*, after the tab saw 3 evaluations. While the run
  is paused, the evaluations left.
- **Evaluations**: *<done> of <total>*.

The inspector shows one card for each knob. A card shows the name, the value
at the last evaluation recorded, the change from the start and a knob bar.
Under the cards are **The knobs now**, **Write approval**, **At the end**
and **Settings of this run**. The cards show the values that the run recorded,
not the machine. **The knobs now** tells you: *The knobs can already be at
the next point: the run writes it before its reading is recorded.*

.. _optimizer-stop:

Pause, resume and cancel
========================

.. warning::

   A cancelled or failed run restores nothing. The machine keeps the last
   point that the run wrote. The tab has no button that writes the start
   values back.

The run checks for a pause only at some points. Hover over **Pause** to see
what it does at this time:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - When you pause
     - What the pause does
   * - During the first tries
     - *Pauses before the first guided step. The first tries left still
       write.*
   * - After the first tries
     - *Pauses when the step under way has finished.*
   * - After the last evaluation, with **Hold last**
     - *Pauses before the run ends.*
   * - After the last evaluation, with **Apply best** or **Restore start**
     - *Pauses before the final write, unless that write has begun.*
   * - The plan is not known
     - *Pauses at the next point where the run checks for a pause.*

When the run is paused, the header reads *Paused after evaluation <n> of
<total>.* During the first tries, it reads *Pause asked after evaluation <n>
of <total>.* because the first tries left still write.

**Resume** takes the place of **Pause**. Click **Resume** to continue from the
same point. Only a person can resume a run.

To cancel a run, do these steps:

#. Click **Cancel run**. The confirmation reads *Cancel this run?* and *The
   machine keeps the last point written. Nothing is restored.*
#. Click **Cancel the run**.

To keep the run, click **Keep running** or **Keep it paused**. After the
cancel, the status chip reads *Cancelling* until the run stops. No control
is available during this time.

.. _optimizer-outcome:

Read the outcome
================

When a run ends, a banner on the stage tells how it ended: *Completed.*,
*Cancelled at evaluation <n>.*, *Stopped at evaluation <n>.*, *Not
approved.* or *Failed.* The banner also tells what the run left on the
machine:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - How the run ended
     - What the banner tells
   * - Completed, **Apply best**
     - *The best point (evaluation <n>) was applied at the end.*
   * - Completed, **Restore start**
     - *The starting setpoints were written back at the end.*
   * - Completed, **Hold last**
     - *The machine holds the last point tried (evaluation <n>).*
   * - Cancelled or failed
     - *The machine keeps the last point written. Nothing was restored.* A
       cancelled **Apply best** run can add *The best point (evaluation <n>)
       was not applied.*
   * - Failed, **Restore start**
     - *What the machine holds is not known: if the run failed while it
       wrote the starting setpoints back, some, all or none of them were
       written. Check the machine.*
   * - Not approved
     - *Nothing was written: the run ended before its writes were approved.*
   * - Read only
     - *Nothing was written: the run could only read the machine.*

In the inspector, the objective card shows *<before> → <best> <units>* and
the evaluation of the best point. Under it, the inspector shows the knob
values that the run left. The switch **Show** selects one of three views:

- **Objective**: the chart of the run, with the mark *stopped* or
  *cancelled* where a run stopped.
- **Knobs**: each knob with its start, its best point and its final value.
- **Evaluations**: the table of all evaluations.

.. figure:: /_static/screenshots/optimizer_outcome_light.png
   :class: only-light
   :figclass: only-light
   :width: 100%
   :alt: The outcome of a completed run: the banner Completed, the facts strip, the Objective view and the objective card in the inspector

.. figure:: /_static/screenshots/optimizer_outcome_dark.png
   :class: only-dark
   :figclass: only-dark
   :width: 100%
   :alt: The outcome of a completed run: the banner Completed, the facts strip, the Objective view and the objective card in the inspector

The run completed and applied its best point, evaluation 39. Captured with
OSPREY |captured_optimizer_outcome|.

When a run ends early, an error banner in the inspector gives the reason:

- *Declined by <login>.*: the owner declined the write request.
- *Its write approval was withdrawn.*: the write authorization was revoked.
- *Its write approval expired.*: the write authorization expired.
- *Nobody approved request <id> within <s> s.*: nobody approved in time.
- *The lease could not be renewed; the run makes no further write.*: the
  run lost its write authorization.
- *The run needs <n> write(s); one authorization allows at most 100000.
  Run fewer evaluations.*

Other reasons are the error text of the service.

Click **Run again** to make a draft from the values of this run. The review
of the draft shows. **Run again** starts nothing.

.. _optimizer-past-runs:

Past runs
=========

The service stores a run when it ends. The runs list shows the past runs
under **Past runs**, by day. To see them in a table, click **Past runs** in
the toolbar. The table has the columns **Started**, **Objective**,
**Environment**, **Model** and **Job**.

Click a row to open the run. Its banner starts with *Run of <day> <time>.*
To go back, click **Back to now**.

To open the menu of a past run, right-click its row, press Shift+F10, or
click **Actions for this run**.

.. list-table::
   :header-rows: 1
   :widths: 25 40 35

   * - Item
     - What it does
     - When it is not available
   * - **Open**
     - Shows the run on the stage.
     - Always available.
   * - **Run again**
     - Makes a draft from its values for review.
     - The run stored no values.
   * - **Compare with the run on the stage**
     - Draws this run behind the run on the stage.
     - The stage shows no ended run, or the runs differ in environment,
       objective or direction.
   * - **Copy run id**
     - Copies the id of the run.
     - Always available.
   * - **Download data**
     - Saves the data as ``<environment>_<timestamp>.json``.
     - Always available.
   * - **Remove from history** or **Put back in history**
     - Removes the run from the list, or lists it again.
     - Another change to the history is not saved yet.

Under the chart of an ended run, **Compare with…** offers other past runs.
It offers only runs that ended, with the same environment, objective and
direction. It does not offer removed runs. **Remove comparison** removes the
other run from the chart.

**Remove from history** asks for no confirmation. A removed run is not
deleted: the optimizer service keeps it, and the agent can still read it.
The list of removed runs is kept for each account. All sessions that name no
account share one list.

At the foot of the runs list, click **Show** to list the removed runs again,
dimmed and marked *removed*. To list one run again, click **Put back in
history** in its menu. To list all of them again, click **Put all back**.

**Clear history…** removes many runs at once. Under **Which runs**, select
one of these choices, then click **Remove <n> run(s)**:

- **All stored runs**.
- **Only the runs the filter shows**, while a filter is set.
- **Only failed and stopped runs**, when the tab knows how one or more runs
  ended.

The current draft or run and the other open drafts and runs stay in the
list.

The service keeps the status of a run for about one hour after the run ends.
After that, **Status** of the past run reads *not known*. Its banner reads
*The service no longer holds the status of this run, so how it ended and
what it left on the machine are not known.*

What the tab does not do
========================

- It cannot restore the start values of a run.
- It cannot delete a past run. **Remove from history** only hides it.
- It cannot upload a model file.
- The set-up form has no field for the read only mode, the surrogate model,
  the environment config or a window around the current value. An edit
  keeps these values of a stored draft.
- The agent cannot start or resume a run.

.. seealso::

   :ref:`optimizer-first-run`
      The first run from start to end, on the Virtual Accelerator.

   :ref:`optimizer-set-up`
      Turn the optimizer on and write environment files and presets.

   :ref:`web-terminal-approve-program`
      Approve or decline the write request of a run.

   :doc:`/how-to/control-systems/switch-control-target`
      Select the machine that the session and its drafts use.
