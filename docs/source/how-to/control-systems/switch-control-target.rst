.. _how-to-switch-control-target:

=====================================
Switch the Control Target at Run Time
=====================================

This page shows you how to move your login between the control targets a running
deployment describes, without rebuilding the project or restarting anything. You can:

- rehearse a piece of work on the **virtual accelerator**;
- run it on the **live machine**;
- rehearse the whole go-live procedure on a **stand-in**.

.. dropdown:: What You'll Learn
   :color: primary
   :icon: book

   - The three control targets, and what each one is
   - The rehearse-then-run workflow, and the two tools it uses
   - What a deployment needs before a target can be selected
   - How to read the target roster, including what its reachability rows can
     and cannot prove
   - What the target switch refuses, and what each refusal is asking you to do
   - How you can tell, at every step, which target a call is about
   - What happens to Bluesky plans while you are on another target

   **Prerequisites:** a deployment that describes more than one control target (see
   `What a deployment needs first`_), and :doc:`use-virtual-accelerator` for the
   simulator itself.

The workflow
============

The point of the target switch is a rehearsal. You have a script, a set of writes or a
plan that you would rather not try for the first time on the real machine. So
you run it against the simulator, look at what it did, and then run it for
real. You do this in one sitting, with the same tools, the same limits and the
same approval prompts on both.

Three control targets
---------------------

OSPREY knows three **control targets**. A deployment has the ones its config
describes, which is often two:

.. list-table::
   :header-rows: 1
   :widths: 12 14 12 62

   * - Target
     - Web Terminal label (default)
     - Kind
     - What it is
   * - ``live``
     - *Live*
     - ``real``
     - The facility's own control system: the gateways written under
       ``control_system.connector.epics``. A write here moves real hardware.
       ``osprey build`` never rewrites that block, so ``live`` means the same
       machine on every deployment.
   * - ``va``
     - *Virtual*
     - ``virtual``
     - The virtual accelerator: a simulator this deployment stands up. It
       serves the same channel names, either from its container over real
       Channel Access or in this process (see :ref:`va-two-venues`). A write
       here moves nothing real.
   * - ``standin``
     - *Rehearsal*
     - ``rehearsal``
     - The **stand-in**: a second soft IOC the deployment runs for itself,
       configured from its own ``control_system.connector.standin`` block.
       It is a target of its own, not a relabelled ``live``. It is operated
       like the real one, which is what makes it worth rehearsing on.

Three more terms run through this page:

- **Kind.** What a target is: ``real``, ``rehearsal`` or ``virtual``. ``live``
  is ``real`` and ``va`` is ``virtual``. ``standin`` is ``rehearsal`` when the
  config shows its endpoint to be the stand-in this deployment runs, and
  ``real`` otherwise. Every surface shows the same kind.
- **Stand-in.** *Stand-in* and *Rehearsal* both name the
  ``standin`` target. The build-profile key
  ``virtual_accelerator.standin: true`` deploys it, and
  ``control_system.type: standin`` makes it the default target.
- **Default target.** The target a deployment starts on before anything has ever
  switched it, and the one it comes home to. ``control_system.type`` sets it.
  A login file can start that login elsewhere; see `A login's own start`_.

.. note::

   **One real machine per deployment.** ``live`` names one machine, and the
   connector blocks are keyed by connector type. So you cannot write a second
   real machine into this config at all, such as the injector beside the ring
   or a second complex's control system.

   A facility that operates two machines runs one deployment per machine. Each
   has its own targets, write posture, limits and archive, behind the same
   login origin if that is convenient. A config that does carry a second
   non-simulated connector block gets no target for it. The controls server's
   log names the block that nothing reaches.

Two tools move between them:

``control_target``
   Reports which target your login is on and where else it could go, with one
   row per target this deployment configures. It is read-only: it opens no
   connections and changes nothing. You can ask it at any moment, including
   before anything has ever been switched.

``control_target_set(target)``
   Moves your login. ``target`` is ``va``, ``live`` or ``standin``, spelled
   exactly. Where the deployment gates it on approval, as the shipped presets
   do, the prompt names the target you would be moving to.

Ask the OSPREY agent for these in plain language: *"what am I pointed at?"*,
*"switch to the virtual accelerator"*. Working on the simulator looks like
working on the machine. Reads, writes, the python executor and notebook cells
all follow the target switch.

There is **one control target per login**, not one per conversation. A
switch made anywhere moves everything: every chat and terminal window, every
notebook kernel on its next cell, and the agent's own tools. That is
deliberate. A target that one window can write to while another window shows
something else is not a safety control.

In the Web Terminal you can also move your login yourself, without asking
the agent. The :ref:`control-target chip <web-terminal-session-posture>` in the
header opens a popover with a **Switch to** button per target. It asks for the
same switch, with the same gate, the same checks and the same refusal reasons.
For a target the gate would refuse, the popover shows why in place of the
button. See `From the Web Terminal`_.

Whether writes may run follows the target too. Your write switch is per
target and starts off on each. So a setpoint the simulator took is refused on
the real machine until you arm that machine from the chip
(:ref:`write-safety-config`). A target switch never arms a write switch. To
check before you move, ask ``control_target``: every row carries its own
``writes_permitted``.

The archive does not follow the target switch. Archive reads:

- keep the deployment's one configured archiver;
- answer only for the targets whose past it holds (see
  `Rehearse on the stand-in`_);
- are stamped with the control target and the archiver that served them, so
  which target a set of history is about is never ambiguous.

Rehearse on the virtual accelerator
-----------------------------------

Start by asking where you are, then move to the simulator::

   > what control target are we on?
   > switch to the virtual accelerator

The target switch starts the new connection **before** it retires the old one. It
proves the new connection by reading one channel through it: the target's
``probe_channel``. Only when that read answers does your login move. A
switch that cannot prove the destination leaves you exactly where you were,
still working, with the reason reported.

Now do the work: run the script, make the writes, look at the results. Nothing
about the tools changes; only the target behind them does.

Go live
-------

A deployment whose default target is the stand-in (``control_system.type: standin``)
starts on ``standin``. There, going to the real machine is one tool call: the
same call, and the same prompts, as on a deployment that never had a stand-in
at all. The ``demo`` preset starts on the simulator (``va``) instead, so there
the stand-in is a target switch of its own before the real machine.

Moving toward the live machine is the direction with the extra gates. Clearing
them **is** the go-live procedure:

#. Read the roster before you ask for the target switch, so you know what will
   happen::

      > what control target are we on, and where else could we go?

   Each row carries ``available_now``. When that is ``false``, the row also
   carries the ``reason`` the target switch itself would refuse with.

#. Put your facility's gateway addresses in
   ``control_system.connector.epics.gateways``. This clears
   ``gateways_missing``.

#. Set ``control_system.connector.epics.probe_channel`` to a channel your
   facility actually serves. This clears ``probe_channel_missing``.

#. Set ``control_system.target_switch.live_gateway_acknowledged`` to the
   hostname of the live gateway this deployment is configured against. This
   clears ``operator_ack_missing``.

#. Ask for the target switch::

      > switch to the live machine

The target switch checks the gates in the order below and reports the first one that
fails. The answer names the nearest thing to fix rather than the whole list.

**A control system the target switch can dial** (``connector_not_switchable``).
The target switch moves a session by pointing a connector host at a Channel Access
gateway. A deployment whose live block is on another protocol has nothing for
it to dial. The refusal names the connector type, rather than sending you to
author a gateways table your control system has no use for. It is not a fault
in the config, and it does not touch the machine. The deployment still runs on
that control system, and its own default target is still where a session comes home
to. What the target switch cannot do is move a session onto it.

**The gateways** (``gateways_missing``).
``control_system.connector.epics.gateways`` names where the live machine is
reached. A facility's gateways cannot be guessed, so nothing usable ships
here. The shipped templates differ:

- The demo template leaves the whole block commented out. There this is the
  first gate, and the live target reads *not configured* until you author it.
- The generic project template writes placeholder addresses instead. They pass
  this gate and fail the probe.

Either way, the edit is the same: put your facility's gateway addresses in the
block.

**A probe channel** (``probe_channel_missing``).
``control_system.connector.epics.probe_channel`` names the channel the target switch
reads to prove the machine answered, before your login moves onto it. It
ships commented out. A facility's channel names cannot be guessed, and a
placeholder would make the live target look ready while naming a channel
nothing answers. Set it to a channel your facility actually serves.

**An operator acknowledgment** (``operator_ack_missing``).
``control_system.target_switch.live_gateway_acknowledged`` must be set to the
hostname of the live gateway this deployment is configured against. By setting
it, you say *"the gateways in this config really are my facility's machine"*.
Nothing infers that. The shipped example value looks like a real hostname, so
no check could tell an operator's answer from a placeholder. This gate is the
live machine's alone. For the stand-in, the line in the build profile that
stood the stand-in up said the same thing. The acknowledgment vouches for the
gateway table, which every login shares, so it is set in ``profile.yml`` and
``osprey build`` refuses it in a login file.

The archive is not a gate. The deployment's own store is the virtual
accelerator's: the recorder samples the simulator and nothing else. The live
machine and its stand-in share the facility's archiver appliance. So no target switch
can put one target's readings into another target's past. See
`Rehearse on the stand-in`_ for whose history each target is shown.

There is one exemption. A login can always come **home** to the deployment's
default target, whichever of the three that is, with none of the gates above
applied. That covers the acknowledgment and the gateway and probe-channel
checks.

Stranding a login away from the target the deployment was built for is the
less safe outcome of the two. Without the exemption, a half-authored default
target would be a target that a login can leave and never come back to.
Half-authored means no gateways yet, the probe channel still commented out, or
a control system reached over something other than Channel Access. Where the default target names a
probe channel, the return is proven with it like any other switch. Where it
does not, the return is made unprobed and the controls server's log says so.

Three things still refuse, coming home as much as going out:

- a target that resolves to no ``control_system.connector`` block at all;
- a ``standin`` block pointed at something other than the stand-in this
  deployment runs;
- a default target whose connector block derives no endpoint at all. It publishes no
  reachability row. So while a controls server is live, it is still refused as
  ``reachability_unknown``: the target-switch gate's reachability rung is
  direction-blind and has nothing to read.

In each of the three, the target switch has nothing to prove the return with.

One more refusal applies to a single login rather than to the deployment. A
login whose own targets leave the default out may not come home to it; see
`A login's own targets`_.

Coming home
-----------

Ask for the default target and the target switch runs like any other, under the exemption
above.

Nothing else brings a login home. Each login's control target and write
switches are recorded on the deployment's durable volume. They outlive
the conversation that set them, a controls server restarting, and
``osprey down && osprey up``. A fresh server adopts the recorded target rather
than resetting it. A login left on the real machine yesterday is still on the
real machine today, so read the chip before you start work.

.. _switch-login-start:

A login's own start
-------------------

Some logins should not start on the deployment's default target. On a
deployment that defaults to the simulator, the write-capable login may be
meant to start on the real machine. Its login file names that target:

.. code-block:: yaml

   # tiers/readwrite.yml
   config:
     control_system.target_switch.start: live

The value is ``va``, ``live`` or ``standin``, and a target this deployment
configures; ``osprey build`` refuses anything else, naming the line. It also
refuses the key in ``profile.yml``, where ``control_system.type`` is the
start, and ``control_system.type`` in a login file. ``osprey upgrade`` rewrites
that type to the matching start (``epics`` to ``live``, ``virtual_accelerator``
to ``va``, ``standin`` unchanged) and lists the login files it leaves for you to
change (:ref:`upgrading-osprey`).

The start is a switch, not a second default. When the login opens and nobody
has switched it yet, the start is asked for once, and the same gates answer
as for any switch:

- Once a login has been switched, it stays where the switch left it.
- A refused start leaves the login on the default target. The chip shows the
  refusal, and the agent's control-context block carries the line
  ``start: live  refused:<reason>``. The start is asked again the next time
  the login opens, not on a timer.
- A read-only run is refused the start, like any switch. Whether a run is
  read-only is decided when it starts, not by the build, so ``osprey build``
  cannot warn you about it.
- Home is still the default target, and ``osprey health`` and the first plan
  lane stay pinned to it.

.. _switch-login-targets:

A login's own targets
---------------------

A start alone fails open. When the start is refused, for example because the
gateway is down, the login stays on the default target. For a login that
exists only to answer questions about the real machine, landing on the
simulator means its answers quietly describe the wrong machine.

To prevent that, name the targets the login may be on at all:

.. code-block:: yaml

   # tiers/ops.yml
   config:
     control_system.target_switch.targets: [live]

The login is then never on any other target:

- The chip and the ``control_target`` tool offer only your listed targets, and
  a switch to any other is refused as ``not_login_target``. That includes the
  way home, if the default is not on your list.
- A list of one target that leaves the default out is also the login's start,
  so you do not need to set ``start`` beside it.
- If your list leaves the default out and the start is refused, or has not
  been answered yet, the login has **no control target**. If the default is on
  your list, a refused start leaves the login on the default, as it would
  without a list. With no control target, channel reads and writes are refused
  as ``no_control_target``, and the message names the start's own refusal.
  Scripts and notebooks raise ``NoControlTargetError`` with the same words.
  Health and the plan lanes refuse in the same words. The chip reads
  *No control target*, and the agent's control-context block reads
  ``target: none`` with the start's line and a ``targets:`` line under it.
- The same holds wherever a login reaches a machine without a channel call:
  archive reads, the channel directory, the viewer's value sets and plan queue,
  and application backends answer for no target rather than for the default.
  The channel directory and application backends learn this from the login's
  record, so in the moment between the login starting and its record first
  being written they still answer for the default.
- Health reads only the default target, whatever target the login is on. If
  your list leaves the default out, it refuses as ``no_control_target`` even
  while the login is on one of its own targets.
- A read-only run is refused the start, like any switch. So in a read-only run,
  a login whose list leaves the default out never gets a control target.
- While the login has no control target, its start is asked again every 30
  seconds, so a start refused because the gateway was down lands once the
  gateway is back. If you have tried a switch of your own in the meantime, a
  refused repeat of the start does not replace the answer you were given.

You can list more than one target, for example ``[live, standin]`` for a login
that may also rehearse. If your list leaves the default out, set ``start`` as
well, because the build cannot guess which of your targets the login starts
on.

``osprey build`` refuses a list that is empty, that repeats a target, that
names something other than ``va``, ``live`` or ``standin``, or that names a
target this deployment does not configure. It also refuses a start that is not
on your list, and the key in ``profile.yml``. Each refusal names the file and
line. A login with no list may be on every target the deployment configures,
as before.

When ``osprey upgrade`` rewrites a login file's ``control_system.type`` to a
start (:ref:`upgrading-osprey`), it does not add a list. Decide for
each login file whether to add one, for example to keep the login to the live machine.

From the Web Terminal
---------------------

You can also do everything above by hand, without a prompt. Click the
control-target chip at the top of the sidebar. The popover lists every control
target this deployment configures: the one your login is on as a card, and
every other one as a row.

.. grid:: 1 1 2 2
   :gutter: 2

   .. grid-item::

      .. image:: /_static/screenshots/control_target_popover_light.png
         :alt: The control-target popover in the light theme, showing the Virtual card with its writes switch, and rows for Live and Rehearsal
         :width: 100%

   .. grid-item::

      .. image:: /_static/screenshots/control_target_popover_dark.png
         :alt: The control-target popover in the dark theme
         :width: 100%

The popover on the tutorial deployment, whose default target is the virtual accelerator: the
*Virtual* card, *Live* still ``not set up``, and *Rehearsal* a **Switch to**
away. Captured with OSPREY |captured_control_target_popover|.

Each target carries:

- **A writes switch.** One widget shows your login's write switch for that
  target and changes it: *off*, *asked* or *allowed*. Narrowing applies as you click,
  and nothing refuses it. Widening asks first. A position your tier or a lock
  forbids is disabled, with the reason on hover.
- **A small ⓘ after the name.** On hover or keyboard focus it shows what
  writing to this target means (*Writes move hardware*, or one of the
  *nothing moves* lines). It also shows the endpoint and the controls server's
  own technical label.
- **Switch to.** A confirmation names where every control read and write goes
  next, and the write state your login arrives in. The row reads
  ``switching…`` until every one of the deployment's control-system servers
  has moved onto the new target. Then the outcome lands on the row:
  ``✓ switched``, or ``✗`` with an operator phrase for the same refusal code
  the agent is given. The gate's own sentence is on the tooltip. A server that
  could not make the move is named, so you know which one to look at. The
  outcome line leaves the row after a minute.

**Turn all writes off**, at the foot of the popover, turns every write switch of your
login off in one click. It stops your login's writes only; other logins keep
theirs. A write switch belongs to one login: two logins on one target never
change each other's writes. :doc:`../web-terminal/operate` walks the whole surface,
including what the chip cannot lift and who can.

One process holds a login's control context at a time, and only that process
moves its target. A second web terminal of the same login moves
write switches as the first does. In place of its **Switch to** buttons, it
shows a phrase naming the holder.

What a deployment needs first
=============================

A deployment can only be moved to a target its config describes. Each target
reads its settings from a connector block of its own. A target with no block is
not offered at all. It has no roster row, rather than a row saying that a
target nobody deployed is unavailable.

.. list-table::
   :header-rows: 1
   :widths: 16 84

   * - Target
     - Its connector block
   * - ``live``
     - ``control_system.connector.epics``: the facility's own, and yours to
       write. The build never touches it.
   * - ``va``
     - ``control_system.connector.virtual_accelerator``: rendered for you, with
       the simulator's gateway pointed at the Virtual Accelerator the stack
       deploys.
   * - ``standin``
     - ``control_system.connector.standin``: derived, and only when the
       build profile asks for a stand-in. See `Rehearse on the
       stand-in`_.

A deployment serving the simulator in process is switchable like any simulator
deployment. With a ``live`` or ``standin`` block in its config, it moves
between the in-process ``va`` and those targets the same way.

One key is not filled in for you. Each target names a ``probe_channel``: the
channel the target switch reads to prove that target is reachable.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Target
     - ``probe_channel``
   * - ``va``
     - Derived by the build from the first readback the simulated models
       hold. A stated value is an override, and the build stops while it
       names a channel the facility file does not hold.
   * - ``live``
     - Shipped **commented out**. A facility's channel names cannot be guessed,
       and a placeholder here would make the live target look ready while naming
       a channel nothing answers.
   * - ``standin``
     - Copied from the simulator's. The stand-in is the same soft IOC over the
       same machine model, so the channel that proves one proves the other. A
       deployment whose simulator names none gets none here either.

A target with no ``probe_channel`` is never switched to, and the roster says
so by name. The one exception is the deployment's own default target: the
login comes home to it unprobed rather than making it unreachable. So
naming the live machine's probe channel is a deliberate act by whoever knows
the facility. It is the same posture as the acknowledgment key above.

Three more keys, all under ``control_system.target_switch:``, bound the target switch
itself:

.. list-table::
   :header-rows: 1
   :widths: 24 12 64

   * - Key
     - Default
     - What it bounds
   * - ``probe_timeout_s``
     - 5
     - How long the new connection gets to read the target's
       ``probe_channel``. After that the target switch is refused and your login
       stays where it was. Raise it where a first read through your gateway
       takes longer.
   * - ``drain_timeout_s``
     - 5
     - How long work already in flight gets to finish on the old target before
       it is torn down regardless. ``0`` tears it down at once.
   * - ``probe_interval_s``
     - 30
     - How often the background reachability check runs.

.. note::

   Changing the target is **not** a config change and not a rebuild.
   ``control_system.type`` only sets the deployment's default target: the target it
   starts on before anything has ever switched it, and the one it comes home
   to. The agent's own setup guidance carries the same rule in its hot/cold
   settings table. Target changes go through ``control_target_set``. Nobody
   should be sent to ``osprey build`` to change which target a login is on.

Reading the roster
==================

``control_target`` answers with one row per target. The row says what the
target *is*, and whether your login may move there **right now**. Where
something has actually measured it, the row also says whether its gateway
answered.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - What the row carries
     - What it means
   * - ``available_now`` and ``reason``
     - Whether your login may switch there at this moment, and if not, why
       not. The reason is the same word the target switch itself would refuse with, so
       the two can never tell you different stories.
   * - ``eligible_from_baseline``
     - The same question, asked as if your login sat on the deployment's default
       target. This is the static view, unaffected by where your login happens
       to be. Take a login on the simulator, on a deployment whose default target
       is ``live`` with no acknowledgment set. This field reads ``false`` for ``live``
       while ``available_now`` reads ``true``. That is the coming-home
       exemption made visible, not a contradiction.
   * - ``endpoints``
     - One entry per configured gateway role (``read_only``, ``write_access``,
       and ``pva`` where it exists), with the host, port and routing mode
       derived from config. Also ``selected_role``: the gateway this
       deployment would actually use. It follows the write verdict, so it is
       the read-only gateway while writes are refused, where the target has
       one.
   * - ``endpoint_tcp`` and ``probed_at``
     - The background check's last observation of that gateway, and when it made
       it. A row older than three probe intervals is marked ``stale`` rather
       than presented as current.
   * - ``writes_permitted``, ``target_kind``, ``probe_channel``
     - Whether writes are permitted on **this target**, its target kind
       (``real``, ``rehearsal`` or ``virtual``), and the channel a target switch
       would prove it with. Two rows of the same deployment can disagree about the
       first one: the write switch is per target, so the simulator may be armed
       beside a real machine that is off.
   * - ``limits_strict``
     - Whether **this target** runs exclusive limits: limits checking on and
       ``mode: exclusive``, so only channels in the limits file can be written.
       Rows can disagree here too, but only from the deployment's config: a
       deployment can state a different mode for one connector type. Unlike
       ``writes_permitted``, no chip toggle moves it. A target whose config
       states neither setting reads ``false``, because a deployment that has
       stated nothing has refused nothing.

The roster is careful about two things. They make it a report you can act on,
rather than one that flatters you:

**It is correct before anything has been switched.** A target nobody has ever
activated is judged from configuration alone, so the roster is useful as a
first question rather than only as an after-the-fact record.

**A reachability row is not offered where nothing measured one.** If no
measurement exists, the row carries no ``endpoint_tcp``. "Not measured" and
"measured as down" are different claims, and they are never spelled the same
way.

.. important::

   **The honest limit of the reachability check.** A gateway reached by
   *address list* rather than by name server reports ``not_applicable``, not a
   status. In that mode, Channel Access (the EPICS protocol OSPREY speaks)
   finds channels by UDP broadcast. A TCP probe proves only that something is
   listening on a socket, not that a channel search would be answered.
   Reporting it as "up" would be a guess presented as a measurement.

   On a stock EPICS deployment, that is exactly the live machine's situation.
   It has no continuous liveness row. Its only real evidence is the probe the
   switch performs: a real read of a real channel, through the connection the
   switch is about to hand you. That probe is why the target switch is trustworthy
   even where the background check has nothing to say.

What the target switch refuses, and why
=======================================

Every refusal names one thing you can act on. Refusals are reported in a fixed
order, from "this deployment may never switch" to "this destination is not
usable right now".

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - What you will see
     - What it means
   * - **This run is read-only**
     - The deployment was started in read-only mode, which is a claim about the
       whole run. A target switch changes control-system state, so a read-only run
       stays on the deployment's default target. Re-run without read-only mode.
   * - **An execution is in flight**
     - A python execution or a notebook cell is running, and it was launched
       against the target it started on. Wait for it to finish or stop it, then
       switch. The refusal names which target the running work is on and who is
       holding it: this session, another session, or a notebook kernel with
       *interrupt that kernel* as the remedy. So you know what to stop rather
       than what to wait for. Asked from the chip, the refusal names a notebook
       kernel by the notebook it is running. Asked through the agent's own
       tool, it names the kernel by its kernel id, which JupyterLab shows
       beside the running kernel.
   * - **A target switch is already in progress**
     - An earlier target switch has not yet reached every control-system server. The
       refusal names the servers still working. Wait for the chip to settle and
       ask again. The request is refused rather than queued, so nothing lands
       later without you. A server that has not launched a connector yet is
       not one of them. It has nothing to move off, so it holds up nobody
       else.
   * - **Already there**
     - Your login is on that target already. The active target always
       answers this, whatever else would also be true of it, unless the login
       may not be on it: then the answer is *not one of this login's targets*.
   * - **Not one of this login's targets** (``not_login_target``)
     - The login file lists the targets this login may be on, and this is not
       one of them. Coming home to the default target is refused the same way
       when the list leaves the default out. Edit
       ``control_system.target_switch.targets`` in the login file if the login
       should reach it. See `A login's own targets`_.
   * - **Switching not supported**
     - The target's connector type is not reached over Channel Access, and the
       switch has no way to dial it. Nothing is missing from the config, and the
       deployment still runs on that control system. A session cannot be moved
       onto it.
   * - **The target is not configured**
     - No connector block for that target, no gateways table, or no entry for
       the gateway role this deployment would select. This is a build or config
       gap, not something a target switch can resolve.
   * - **No probe channel**
     - The target names no ``probe_channel``, so nothing could prove it
       reachable. For the live machine this is the shipped state. See
       `What a deployment needs first`_.
   * - **The stand-in is not this deployment's**
     - ``standin`` is refused unless the endpoint its block selects really is
       the stand-in this deployment co-deploys, on that port over loopback.
       Anything else, such as a tunnel or a gateway someone repointed, is a
       machine in its own right. It must not sit behind a soft label. Use
       ``live`` for the machine your facility runs.
   * - **A simulated present with an invented past**
     - The target switch refuses to move to a target that this deployment stands up
       for itself and serves over the network, while the deployment's archiver
       is the mock one. Those targets are the virtual accelerator from its
       container, and the stand-in. The mock archiver makes history up at read
       time. The pairing would put a made-up past next to a modelled present,
       with nothing linking them. See "The honesty rule" in
       :doc:`use-virtual-accelerator`.
   * - **The live machine's gate**
     - The operator acknowledgment, the live machine's alone. See `Go live`_.

Two more refusals arrive *after* a target switch rather than instead of one. Both
exist for the same reason: something was approved for one target, and it
must not quietly land on another.

- **A write approved before the target switch.** Every write carries the target and
  the generation it was approved under. The generation is a counter that every
  switch advances, so even a round trip back to the same target retires older
  approvals. The write refuses if either one moved before it executed. Nothing
  is written. Ask for the write again on the target you actually mean.
- **A python execution that outlived the target switch.** A running script keeps the
  target it was launched with. Once your login moves past that point, the
  script's writes refuse rather than being redirected. A notebook cell refuses
  the same way and says to re-run the cell, because a kernel re-reads the
  target before every cell (:doc:`../web-terminal/notebooks`).

Finally, ``osprey health`` stays deliberately pinned to the deployment's default target
while a login is on another target. It says so rather than following along: it keeps
reporting against the default target, with an added line naming the targets. It talks
to the deployment's own configured stack, which a target switch does not move.

Failures name the target they happened on
=========================================

On a deployment with more than one target, "the read of ``SR:...:RB`` timed
out" means something very different on the live machine than on the
simulator. So every control-system failure envelope names the target the
login was on when it failed. That covers a connect failure, a
timeout, a limits refusal, and a write the control system itself denied. The
envelope carries:

- a human clause in the message
  (``active target: Live — writes move hardware at 10.0.0.5:5064``);
- a machine-readable ``details.active_target`` block carrying the target name,
  its label, and the endpoint where the configuration knows one.

The agent narrating a failure, and any script asserting on one, can attribute
it to the right target from the payload alone. Neither has to reconstruct the
answer from memory.

.. _control-target-in-prompts:

Knowing which target you are on
===============================

OSPREY tells you which control target you are on at every step:

- **Every approval prompt names the target in its first row**, not only the
  write prompts. A queue start, a patch or an execution all name it too, so you
  never learn to read its absence as safe. The prompt names:

  - the live machine as ``Live — writes move hardware``, with the gateway the
    deployment actually holds (a ``host:port`` longer than 63 characters is cut
    there, the words before it never are);
  - the stand-in as ``Rehearsal — nothing moves``;
  - the virtual accelerator as ``Virtual — nothing moves``.

  A write tool of your facility's own MCP server is always named as
  ``Live — writes move hardware``, whatever target you are on, because the live
  machine's write switch decides it. That row shows no gateway: OSPREY does not
  know where the server connects.

  If the target cannot be read at all, the row says so explicitly instead of
  disappearing. The web terminal names the same targets by what they are
  (*Live*, *Rehearsal*, *Virtual*, or the deployment's own configured names)
  and keeps these technical labels on its tooltips.

  Below that row and the one that names the tool, every line that describes the
  call starts with ``>``. A line that reads like the prompt's own, a target or
  a closing sentence, but stands behind a ``>`` is text of the call. A line too
  long for one row goes on behind ``> ↳``, so its tail does not pass for a line
  of its own. The blanks it is broken at start that next row. A blank that ends a
  line is shown as ``\x20``, and a long run of blanks by its count,
  ``[25 blanks]``.

  A prompt shows a character as it is only where Claude Code's dialog was
  measured to draw it so: Latin, Greek and Cyrillic letters, Chinese, Japanese
  and Korean, punctuation, mathematics, the arrows ``← ↑ → ↓ ⇒`` and most
  symbols. Any other is shown by its code point, ``\x{e1c}`` for a Thai letter. A
  name in Thai, Hindi, Hebrew or Arabic, an accent typed as a character of its
  own, or a blank other than the space bar's therefore reads as code points. A
  backslash that would read as such a spelling is spelled out too, ``\x5c``. So
  the prompt does not make two names look alike that a terminal would draw
  differently.

  Letters of different scripts can still look alike: ``SR01A`` with a Latin A and
  ``SR01А`` with a Cyrillic one read the same. Do not tell them apart by eye. Where
  :ref:`limits checking <limits-checking-config>` is ``exclusive``, a write to a
  channel that is not in the limits database is refused, whatever its name looks
  like.

  A terminal shows only the first ten rows of a prompt, and fewer where they hold
  very many characters. A prompt it may cut says so in its third row, with its
  length: ``LONG: 28 lines.`` Decline it and ask again in the web chat, which
  shows the whole prompt. The marks and the count are for
  a window at least 140 columns wide. In a narrower one a line can go on without
  its mark, and a prompt can be cut without saying so.
- **Results and artifacts are stamped.** Archive reads carry the control
  target and the archiver that served them, so a saved plot still says what it
  is about a week later.
- **The target is visible in the Web Terminal.** It shows in the activity
  stream as work happens. It also shows on the :ref:`control-target chip
  <web-terminal-session-posture>` in the header, which names the target your
  login is on and the write state on *that* target:
  ``● Virtual · writes allowed``, ``● Live · writes locked``. The write
  state is per target, so a login can arm the simulator and leave the live
  machine read-only. The chip is where that shows.

  The terminal tells the chip when the record moves. So the chip repaints as
  soon as a target switch lands, whoever made it and in whichever window. It falls
  back to the deployment's default target when none can be resolved.
- **The choice outlives the conversation, so read it before you work.** The
  target is recorded on the deployment's durable volume, and a restart adopts
  it rather than resetting it. Your login can be sitting on the real machine
  when you open it. Check the chip, and remember that coming home is a target switch
  like any other.

Bluesky plans while switched
============================

A Bluesky **plan lane** is a whole plan stack (bridge, queue manager, worker)
wired at build time to one target. Every deployment renders one.

By default every deployment has a single lane, and the build writes its target
from the control target its wiring reaches:

- on a ``standin`` default target, ``standin``;
- otherwise, beside a deployed virtual accelerator, ``va``, whatever the
  default target is. On a ``live`` default target, plans are then refused
  until you switch to ``va`` or add a second lane;
- where the build cannot see the control system (a Channel Access address passed in
  from the host, or an externally-run RE Manager), the target you declare as
  ``services.bluesky.target`` (:ref:`profile-bluesky`).

``queue_status`` reports the lane's target. Queueing or starting a plan is
**refused** while your login is on a target the lane does not serve,
and the refusal names the lane's target. Adding a second lane is a deployment
change rather than something to retry.

Setting ``bluesky.second_lane: true`` in the build profile renders a second
complete lane. Which target each lane serves is **derived**, never authored:

- The first lane serves the deployment's default target.
- The second lane covers the other control target of interest. A ``live`` or
  ``standin`` default target gets a ``va`` lane, and a ``va`` default target gets a
  ``live`` lane.

A ``standin`` lane dials the co-deployed soft IOC by name, so there is nothing
for you to supply. A ``live`` lane always dials the facility's own gateway
through ``EPICS_CA_NAME_SERVERS``. ``osprey up`` refuses to start rather than
let that lane come up searching for channels at nowhere.

With two lanes, the target switch stops being a refusal and becomes an address:

- A plan is routed to the lane serving your login's target.
- ``queue_add`` reports the lane it bound the plan to.
- ``queue_start`` must name that lane. So a plan composed for the simulator
  cannot be started on the real machine because your login moved in between.

On either deployment, the ``lane`` argument of ``queue_add``, ``queue_start``
and ``queue_remove`` takes only the lane ids the deployment renders, and each
tool lists them. A control target name such as ``va`` is not a lane id and is
refused with ``unknown_bluesky_lane``.

Switching moves which lane is addressed. It does not restart any lane's
containers. See :doc:`../bluesky/index` for the plan stack itself.

The **BLUESKY panel** follows the same two-lane deployment with a picker of its
own. It does not follow the control target: you choose which lane the panel
shows, in the panel. The lane picker in the panel's toolbar shows which target
it is pointed at. Switching lanes there reloads the panel
onto the other lane's bridge. Its plans, shared draft, queue and results all
move together, and starting the queue uses that lane's own launch token. A
single-lane deployment shows no picker, and nothing about its panel changes.

Rehearse on the stand-in
========================

A generated project describes a simulator and a facility gateway. But the
gateway may not exist yet, or not be reachable from this laptop, so you cannot
try the ``live`` half of this page at all. A **stand-in** gives you
something to rehearse the procedure on. It is a second soft IOC the deployment
runs for itself, deployed as a third control target of its own.

Setting ``virtual_accelerator.standin: true`` in the build profile deploys
it, and the ``demo`` preset ships that line on. From it, the build derives the
stand-in's own ``control_system.connector.standin`` block and nothing
else: where the stand-in listens, and what proves it reachable. The ``epics``
block beside it is untouched. So a facility already pointed at its own control
system can stand a rehearsal up next to it, without losing sight of its
machine.

**Limits are the profile's to state.** Limits are optional, and the limits
pair lives in the profile's ``config:`` block. The stand-in gets no block of
its own, so it runs the deployment-wide pair:

.. code-block:: yaml

   config:
     control_system.limits_checking.enabled: true
     control_system.limits_checking.mode: optional

``mode: exclusive`` means only channels in the limits file can be written.
``mode: optional`` means channels in the file are held to their limits, and
every other channel is written with no limits. ``enabled: false`` means no
limits at all. A ``control_system.connector.<type>.limits_checking`` block
replaces the pair above for that type alone. It must state both settings, or
``osprey build`` and ``osprey validate`` refuse it.

**Three rows on the roster.** Ask where the deployment could go and you get one
row per configured target::

   > what control target are we on, and where else could we go?
   > switch to the stand-in

``control_target_set standin`` moves your login the same way every other
switch does: the probe, the approval prompt, and the write posture that follows
the target. From there, ``control_target_set live`` walks the real go-live
path (`Go live`_) against a target that cannot move a magnet.

**Start there rather than switch there.** ``osprey set connector=standin``
writes ``control_system.type: standin`` into the profile. From the next
``osprey build``, the deployment *starts* on the stand-in. Use this posture for
a deployment that is not yet wired to its facility, or whose machine is down.

Flipping it back takes three settings, not one, because the archive goes with
the machine. The ``va_archiver:`` block is the virtual accelerator's store: the
simulator's generated and recorded history. The build refuses to serve a
simulated store as the facility's past. So in the same step, you drop the
store and point the archiver at the one that records the facility's machine:

.. code-block:: bash

   osprey set connector=epics                      # your control system
   osprey set config.archiver.type=epics_archiver  # the archiver that records it
   osprey set va_archiver=null

``epics`` stands for your control system; see :doc:`use-connectors` for the
others and their archivers.

``osprey init`` does not offer the stand-in. The build refuses
``control_system.type: standin`` on a profile that asks for no
``virtual_accelerator.standin``. Both would name a target the deployment
does not run.

**The label stays honest.** Nothing calls the stand-in the live machine. The
banner reads ``Rehearsal — nothing moves``, and the roster says the same. The
control-target chip in the web terminal's sidebar reads *Rehearsal*, named for
what the stand-in is for, with the technical label kept on its ⓘ tooltip. The
stand-in carries a real machine's posture (the same limits, the same approval
prompts) because it is operated as one, not because a write reaches the
facility. What the stand-in rehearses is the procedure, not the risk.

**Two simulators, one view.** The virtual accelerator and the stand-in are
each answered by a simulator of their own, from one image and one simulator
view. A write on ``va`` does not show on the stand-in, and each holds its own
active scenario set (see below).

**The archive belongs to the machine.** The stand-in rehearses your real
machine, so the past it is shown is the real machine's:

- the ``epics_archiver`` appliance when the deployment names one (a
  ``mya_archiver`` or ``doocs_archiver`` block is the facility's archive in
  the same way);
- no archive otherwise.

It is never shown the simulator's store. That store stays the virtual
accelerator's: the recorder samples the simulator, and the history generated on
the first deploy is the simulator's own. So a trend read on the stand-in and
one read on the live machine come from one archive, the way a rehearsal
should.

**Each simulator target has its own scenarios.** The simulator and the stand-in each
hold an active scenario set, so the stand-in can run a set of errors while the
simulator runs the base scenario. ``osprey sim apply --target standin <names>``
replaces the stand-in's set and ``--target va`` the simulator's; without
``--target`` it acts on the deployment's default target when that is ``va``
or ``standin``, else on ``va``. The logbook and
the stored archive follow the simulator's set, so a set applied to the
stand-in changes its telemetry and nothing stored.

On a laptop the second container is a real cost: a second simulator runs for
the life of the deployment. Delete the line when the rehearsal is over.

.. seealso::

   - :doc:`use-virtual-accelerator` — the simulator itself, the archive it
     deploys, and the one configuration the stack refuses.
   - :ref:`profile-virtual-accelerator` — the build-profile keys behind the
     simulator and the stand-in.
   - :doc:`/architecture/python-executor` — how executions are launched, and what
     the target stamp pins them to.
   - :doc:`../bluesky/index` — the plan stack that plan lanes belong to.
