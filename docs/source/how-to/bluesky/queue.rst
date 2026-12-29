===================
Plans and the Queue
===================

Three sentences carry everything on this page. Plans live in a **queue
server** that survives restarts — not in the agent, not in the panels. The
queue is either **armed** — a plan you add runs at once, and so does every
plan added after it — or **stopped**, where plans wait until someone starts
it; sending a plan toward the machine is the guarded step, whichever click
does it. **Stopping is never locked** — no token, no switch, no state can
take the stop and abort buttons away.

A project built from the ``demo`` preset comes up armed
(``bluesky.queue_autostart``), so the everyday flow is one click: **Run**.
Stop or Abort leaves the queue stopped until the next **Start**. A restart
never starts a queue that has plans in it: the queue comes back as it was, or
stopped. An empty queue comes up armed again after the whole stack restarts.

.. raw:: html
   :file: ../../_diagrams/bluesky-queue.html

Everything below is the same queue seen from three sides — pick the one you
work in.

One queue, three ways to drive it
=================================

.. tab-set::

   .. tab-item:: Panels

      The **PLAN** tab composes; the **BLUESKY** tab runs and watches. A
      status chip in BLUESKY's toolbar names the queue's state on every view —
      *ready*, *running*, *awaiting approval*, *stopped*, *stopping after
      current*. Click the chip to read what each button does.

      - **Run** (PLAN) — on an armed queue, queues exactly the draft on your
        screen after a confirming click, and it runs now. On a stopped queue
        the same button reads **Add to queue**: the plan waits.
      - **Start** (BLUESKY, Queue view) — arms a stopped queue: it runs
        everything waiting, in order, and whatever is added later. It starts
        the queue you are looking at. If the list moved between your glance and
        your click the start is refused with the bridge's own sentence, and
        nothing is started. The panel's live stream brings the new list in, and
        a click sends whatever the stream has delivered by then — so a click
        that follows the refusal immediately can meet it a second time. While
        the queue cannot be read, the list says *Queue contents unknown* and
        Start is off; *Nothing queued* always means the queue was read and is
        empty.
      - **Stop** and **Abort** (BLUESKY) — never disabled. Stop lets the
        current plan finish; Abort stops it right now, after a second,
        confirming click. A device with a stop command is sent it; one
        without keeps moving to its target. Both leave the queue stopped. They sit on the Queue view always,
        quiet while nothing moves, and appear on the other views whenever a
        plan is moving or the state is in doubt.
      - **Clear waiting plans** (BLUESKY, tile **⋯** menu) — drops every
        waiting plan. You confirm it at the top of the Queued card. The running
        plan is Abort's.
      - Every queued row has reorder (↑ ↓) and remove (✕) buttons — the queue
        is editable right up until it runs.
      - **History** lists finished runs. Each row's ✕ removes that run from
        the list. **Clear history** in the tile **⋯** menu removes them all,
        after you confirm at the top of the History card. The Results view
        offers **Remove from history** for the run on screen. Run data is kept
        — see *Where the data lives*.
      - Under those runs, History also lists **what was taken off the queue**
        — one quiet row for every plan removed, whether one at a time or by
        clearing the queue, and one for every plan aborted. Each gives the time
        and the name of whoever asked. It is the only place a withdrawn plan is
        still named: the queue server keeps no record of one. A row with no name
        means the request authorised without naming anybody, which some do. The
        rows are a record of what happened, and nothing on the queue is allowed
        or refused because of them. **Clear history** empties both halves.

      See :doc:`/how-to/web-terminal/panels` for where these tabs live.

   .. tab-item:: Chat with the agent

      Ask in plain language — "queue that plan and start it", "stop the
      queue", "abort the plan" — and the agent drives the same queue with a
      small set of tools:

      - ``get_draft`` / ``set_draft`` — compose the shared draft you see in
        BLUESKY's Plans view.
      - ``queue_add`` — queues the pinned draft; on an armed queue that runs
        it. ``queue_start`` — arms a stopped queue. Both ask for your
        approval at the write switch's *asked* position, and both are switched off
        entirely while the project's control-system writes are disabled.
      - ``queue_stop`` / ``stop_run`` — the two halts. Never switched off.
      - ``queue_list`` / ``queue_status`` / ``list_runs`` / ``get_run_data``
        — read what is queued, running, and measured.
      - ``get_run_figure`` — read the same figure the BLUESKY panel is
        drawing, so you and the agent are discussing one picture.

      A bundled skill (``operating-bluesky-plans``) teaches the agent this
      flow, so you rarely need to name a tool yourself.

   .. tab-item:: HTTP API

      The panels and the agent both talk to the **Bluesky bridge**, and your
      own tooling can too:

      .. code-block:: text

         POST   /queue/items        add the current draft revision (runs at once
                                    on an armed queue — then needs the launch token)
         POST   /queue/plans        add one named plan with its arguments, without
                                    the draft: {plan, args, confirmed} (on an armed
                                    queue it needs the launch token and
                                    confirmed: true)
         POST   /queue/start        arm the queue (needs the launch token; may name
                                    the queue it means — expected_plan_queue_uid)
         POST   /queue/stop         stop after the running item, and disarm
         POST   /queue/abort        abort the running plan, and disarm — never gated
         POST   /queue/items/<uid>/move
                                    move one waiting item (reorder; ungated)
         DELETE /queue/items/<uid>  drop one waiting item
         DELETE /queue/items        drop every waiting item
         GET    /queue              what is queued and running, and the queue's own
                                    plan_queue_uid
         GET    /queue/removals     what was taken off the queue, newest first,
                                    and who asked (X-Osprey-Owner names the asker)
         GET    /runs               recent runs; /runs/<id>/data for the numbers,
                                    /runs/<id>/figure for the plotted view,
                                    /runs/<id>/export for the whole run as a
                                    CSV or parquet file
         DELETE /runs/<id>          remove one finished run from the list
         DELETE /history            remove every finished run from the list

      ``POST /queue/start`` takes one optional body field,
      ``expected_plan_queue_uid``: the ``plan_queue_uid`` that ``GET /queue``
      reported when you last read it. Sending it back means *start this
      queue*. If an item was added, removed or re-ordered in between, the start
      is refused with ``409 queue_changed_since_approval`` and nothing is
      started. The refusal reports the queue's current uid so a client can say
      what moved; it is not a uid to start with. Read ``GET /queue`` again, let
      somebody look at what it now holds, and send the uid from that read. Omit
      the field and the start arms whatever is queued now. Only the bridge
      itself takes a start without it: the BLUESKY panel's own server refuses
      one with ``400``.

      Every refusal comes back with a ``detail`` object of the form
      ``{"code": ..., "detail": ..., "retryable": ...}`` — a stable code for
      software to branch on, a sentence for a human to read, and whether
      trying again can help. The panels and the agent
      show that same sentence, so every surface describes the same event
      the same way.

Managing the queue
==================

The queue is a plan of what the machine is about to do, and it stays
editable while idle: reorder items, remove them, keep adding. Two honest
quirks worth knowing:

- **Progress can be absent, and absent is not zero.** Plans that cannot
  predict their total point count report "N points so far" rather than a
  made-up percentage.
- **The run list is recent history, not the archive.** A run the list has
  forgotten still has its data — see *Where the data lives* below.

.. dropdown:: What needs arming — the full picture
   :color: info
   :icon: shield-check

   The **launch token** is a credential the deployment holds; it guards
   exactly the operations that send work toward hardware.

   .. list-table::
      :header-rows: 1
      :widths: 55 45

      * - Operation
        - What it needs
      * - Compose or edit the shared draft
        - Nothing — composing never touches hardware.
      * - Add to a **stopped** queue
        - Nothing — the item just waits.
      * - Add to an **armed** or **running** queue
        - The launch token — this hands work straight to the machine. On the
          ``demo`` preset the queue is armed by default, so this
          is the everyday case.
      * - Start (arm) the queue
        - The launch token.
      * - Stop the queue / abort the running plan
        - Nothing. Ever. Anywhere.
      * - Withdraw a pending stop
        - The launch token — it lets the queue keep draining.

   The agent is held to a harder rule on top of this: on a tier whose
   ``control_system.writes`` is ``never``, its ``queue_add`` and
   ``queue_start`` tools are denied outright — it cannot queue or start
   anything, even on an idle queue. Its halts and its read tools are never
   taken away.

   On an armed tier, each lane is bound at build time to one machine,
   and the write verdict for that machine is asked on every call
   (:ref:`write-safety-config`). With your write switch for the lane's target off,
   ``queue_start`` is refused with ``writes_disabled`` and the verdict's
   reason. ``queue_add`` still adds to an idle queue — the item is added
   unarmed, with ``writes_refused`` and the reason in its result — and is
   refused only where adding would mean executing.

   In a deployed control room the agent holds the launch token only where the
   deployment grants it, and it is granted **per lane**: to a tier whose
   ``control_system.writes`` is not ``never`` and that also runs the bluesky MCP
   server. The token is a ceiling; your write switch still decides each write.
   Where it is granted, the agent's
   ``queue_start`` arms the queue itself, and your approval of that tool call
   (or your *allowed* switch) is the arming decision. Where it is not, ``queue_start`` is refused with
   ``launch_token_invalid`` and the start stays with you, from the BLUESKY
   queue panel's own **Start** button.

   What you approve when you approve a start is **the queue you were shown**.
   The prompt lists it and records which queue it listed, for that session and
   that lane; the tool quotes it back, and the bridge refuses the start if an
   item was added, removed or re-ordered in between
   (``queue_changed_since_approval``). Nothing is started and nothing is
   re-bound to the new list — a queue you never saw is not a queue you
   approved. Read the queue again, see what it now holds, and start again,
   which puts a fresh prompt in front of you. A prompt that had no queue to
   list binds nothing, and its start runs the queue as it stands.

   Listing the queue means reading it over the bridge while you wait, so the
   two arming prompts — ``queue_add`` and ``queue_start`` — are given 30
   seconds where the other prompts are given five. The listing itself stops at
   around 20 of those; the rest is headroom, so a slow bridge costs you some of
   the detail rather than the prompt.

   A plan is also bound to **whoever queued it**. Queued through one of
   OSPREY's named doors — the PLAN tab, the BLUESKY panel in its web-terminal
   tab, the agent's ``queue_add`` — onto a lane this deployment runs, a plan
   carries that person's name, and its writes follow that person's tier and
   write switch (:ref:`web-terminal-session-posture`) wherever the plan runs.
   The lane reads the person's tier from the login→tier map the build renders
   into its config; a name the map does not hold is refused.

   At *asked*, a queued plan that writes moves nothing until its owner
   approves its writes. It files one request for the setpoints and commands
   it will send, and the chip reads *awaiting approval*; its note names who
   must approve.
   Approve it from the web terminal's write switch (**Programs → Review**) or
   with ``osprey write-authorization approve``. A plan that needs more steps,
   a wider range or more time asks again, at most three times per run. At
   *allowed* the plan approves its own writes. Turning the switch to *off*
   while it waits ends the plan and withdraws the request. A denial, or a
   request nobody answers within 15 minutes, ends the plan; nothing is
   restored on its behalf. Abort drops the plan and its request.

   Not every route in is a named one. The same panel served at an address of
   its own is a service door rather than a terminal, and a login there names
   nobody. The queue server, in turn, is the facility's rather than OSPREY's,
   so a plan can reach it without passing an OSPREY door at all. Either way the
   plan carries whatever name it claims, or none. A claimed name binds that
   person's write switch; a plan with no name writes nothing, refused
   ``owner_unknown`` — a breaking change from earlier releases, where it ran
   at what the deployment armed for the lane. A lane whose plans run on the
   facility's own worker sits outside all of
   this, and a name shown on one of its items is a label rather than a gate.

   On a two-lane deployment the BLUESKY panel carries a **lane picker** in its
   toolbar, labelled by the machine each lane drives. The panel is bound
   to one lane at a time — plans, shared draft, queue and results all follow
   the picked lane, and its Start button arms with that lane's own token —
   so what you see and what a click starts can never belong to two different
   machines.

.. dropdown:: When something is refused
   :color: info
   :icon: alert

   A refusal always says why. Every queue refusal also carries
   ``retryable``; only ``retryable: true`` means trying again can help. The
   codes you will actually meet:

   ``stale_draft_revision`` / ``draft_revision_already_launched``
      The draft changed since you looked, or that exact revision has already
      been queued once. Re-read the draft; edit it to mint a fresh revision
      for a repeat. After an emergency stop, the stopped revision can be
      added again unchanged, once its copy is out of the queue.

   ``launch_token_invalid``
      The operation was armed and the caller held no valid token. Nothing was
      started. An agent meets this where the deployment did not grant it a
      token, or where the token it holds does not match the bridge's — hand
      the start to the operator.

   ``launch_token_required``
      The operation was armed and this deployment has no launch token
      configured at all, so nobody can arm it through that route. Nothing was
      started.

   ``browse_only_connector``
      This deployment cannot execute plans at all — it is a deployment
      serving the simulator in process. Composing still works; the refusal
      names the command that serves the simulator from its container.

   ``invalid_item``
      The staged arguments are not a valid set for the plan: a required
      parameter is missing or two values contradict each other. Nothing was
      queued. Correct the draft and add the new revision.

   ``confirmation_required``
      A plan was added by name (``POST /queue/plans``, the route a
      :ref:`button of an operator screen <canopy-queue-plan>` uses) while the
      queue was running or set to start by itself, and the request did not
      say that a person confirmed it. Nothing was queued. Confirm the dialog
      of the button, or add the plan while the queue waits.

   ``plan_registry_unreadable``
      The bridge could not read its plan registry, so it could not check the
      arguments. Nothing was queued and the draft's revision is still unused,
      so add the same revision again.

   ``session_plan_unvalidated``
      An agent-written plan must pass validation, byte for byte, before it
      runs — see :doc:`write-plans`.

   ``queue_changed_since_approval``
      The start named a queue, and the queue moved before the start arrived —
      an item was added, removed or re-ordered. Nothing was started. Read the
      queue again, check what it now holds, and start again.

   ``interrupted_item_in_queue``
      The queue still holds a plan someone stopped — see the next dropdown.

   ``manager_not_configured``
      No queue server is configured for this deployment. This needs an
      operator to redeploy, never a retry.

   ``manager_unreachable``
      The queue server is not answering — often it is simply still starting.
      Wait a moment and retry.

   ``enqueue_outcome_unknown``
      The queue server did not answer an add, and the queue could not be read
      after it, so the plan may already be queued. Do not retry. Look in the
      queue and the history for the plan; if it is in neither, edit the draft
      and add the new revision.

.. dropdown:: After an emergency stop
   :color: info
   :icon: stop

   A stopped plan does not vanish. The queue server records the run in
   history **and puts a copy of the item back at the front of the queue**, so
   a human can decide what happens next. Until that copy is removed, every
   attempt to start the queue is refused — a plan someone emergency-stopped
   can never sneak back onto the machine.

   Removing it is the deliberate step: the ✕ on its queue row, or the
   assistant's ``queue_remove`` tool — which asks for your approval, so the
   decision stays yours either way. To run it again afterwards, add the
   draft again. The stopped revision is accepted once more without an edit,
   and the start that runs it asks for approval like any other.

.. dropdown:: Where the data lives
   :color: info
   :icon: database

   - **While a plan runs**, the panels and the agent read live rows from the
     bridge's own buffer.
   - **After that**, the data is durable in **Tiled**, the deployment's data
     store (part of the tutorial preset; optional elsewhere) — it outlives
     the run list, the queue server's history, and any restart. A run id
     whose entry has aged out of the list still answers with its data.
   - **The queue itself** lives in the queue server's own storage, so a
     bridge restart changes nothing about what is queued. The one gap: live
     rows of a run that is happening *during* a bridge restart are missing
     from the live view until the next run starts — the run itself keeps
     going and its data still lands in Tiled.
   - **Removing a run from History** forgets the list entry, not the data.
     Clearing the history clears the queue server's own record; removing one
     run hides it from OSPREY's list — the panel and the agent alike — and the
     bridge remembers that across its own restarts.
   - **What was taken off the queue** is the bridge's own record and survives
     its restarts too. The newest few hundred withdrawals are kept, and
     clearing the history clears them along with the runs they are listed
     beside.

.. dropdown:: For deployers — what is running
   :color: info
   :icon: server

   A project built from the ``demo`` preset brings the whole
   stack up with ``osprey up``: the **bridge** (the HTTP front door,
   port 10080), the **queue server** with its own storage, the **bluesky-web**
   sidecar serving the BLUESKY panel (port 10071), the **Virtual Accelerator** (the
   preset's default control system), and — when enabled — **Tiled** (port
   10070). Those are the deployment's port layout at its default base
   (:ref:`reference-ports`). The launch token is minted automatically at deploy
   time and stored in the project's ``.env``.

   The build profile's ``bluesky:`` block can pin those ports, and sets the
   Tiled store, which plans the catalog carries, and the device file plans may
   drive or record — see :doc:`/reference/configuration/profile`. Whether the
   queue comes up armed is ``bluesky.queue_autostart``: on in the
   ``demo`` preset, off unless a deployment says so. When the bridge starts, it
   arms the queue only if the queue is empty and the queue server has no plan
   worker yet, as after its own start. So a restart never starts a queue that
   has plans in it: the queue comes back as it was, or stopped, and a stopped
   queue waits for **Start**. On a queue server that the facility runs itself,
   only **Start** arms the queue.

   Whether a deployment can execute plans at all is decided by its control
   system. The queue worker builds its devices over Channel Access, so the
   connectors that speak it execute plans — ``epics``, ``virtual_accelerator``
   and the stand-in — and every other one browses. A deployment serving
   the simulator in process browses because it speaks no Channel Access; a
   connector for another protocol browses because no device layer for it
   exists yet, which is a gap in the plan stack rather than a property of the
   facility. The panels and the agent both surface this as a capability
   banner; on a deployment serving the simulator in process it names the flip:

   .. code-block:: bash

      osprey set config.control_system.connector.virtual_accelerator.serving=container

   Run ``osprey build`` and ``osprey up`` afterwards to carry the change into
   the running stack. That switch needs a real archive behind it: a deployment
   created from the ``demo`` preset has one and the flip just
   works; one still reading the mock archiver is refused at build time, and told
   to point ``archiver.type`` at a store its deployment writes first — see
   :doc:`../control-systems/use-virtual-accelerator`.

   One timing detail worth knowing: the channel limits a plan's writes are
   checked against come from the records in ``facility/limits.yaml``,
   which ``osprey build`` renders into the limits database it stages for the
   plan lane. So widening or
   tightening a limit in your deployment repository reaches the queue server at
   the next ``osprey build`` (and ``osprey up``) — not the moment you save the
   file.

.. seealso::

   :doc:`run-first-plan`
      The worked example, from asking to watching points land.

   :doc:`write-plans`
      Trust tiers and adding plans of your own.

   :doc:`/how-to/control-systems/use-virtual-accelerator`
      The connector that makes a deployment able to execute.
