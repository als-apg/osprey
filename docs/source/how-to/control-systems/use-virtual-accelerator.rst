.. _how-to-use-virtual-accelerator:

===========================
Use the Virtual Accelerator
===========================

How to run the demo tutorial against a **Virtual Accelerator**.
The Virtual Accelerator is a containerized simulator that serves real EPICS
Channel Access. PyAT physics runs behind the channels your facility wires to a
lattice, so correctors move and BPMs respond.
How it is put together is :doc:`/architecture/virtual-accelerator`.

.. dropdown:: What You'll Learn
   :color: primary
   :icon: book

   - What the Virtual Accelerator is (and is not)
   - What ``control_system.type`` selects, and which control target each value names
   - Which channels the simulator serves, and what the build will not invent
   - Pointing a project at the Virtual Accelerator the stack already deploys
   - Moving between the control targets a running deployment describes
   - The simulator's two venues, and why plans go browse-only in process
   - Applying, stilling and writing simulator scenarios
   - Write limits
   - The stored archive the stack deploys, and the one pairing it refuses

   **Prerequisites:** Docker (or Podman) installed; the demo
   tutorial project (see :doc:`/getting-started/demo`).

Overview
========

The demo tutorial ships interchangeable control-system backends,
selected by a single ``control_system.type`` value. The value picks the machine
the deployment **starts** on:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - ``type``
     - Backend
   * - ``virtual_accelerator`` *(default)*
     - The simulator. Served from its container, it speaks real EPICS Channel
       Access: the magnet setpoints your facility wires to a deck drive a live
       pyAT lattice and BPM readbacks respond, and every other channel is
       composed by the same simulation engine. The tutorial's default, and
       deployed as part of its stack. The same simulator can also run in
       process, with no container; see `Two venues`_.
   * - ``epics``
     - Production EPICS, pointed at the facility gateway. Untouched by this
       guide.
   * - ``standin``
     - The **stand-in** — a second soft IOC the deployment runs for
       itself, served by the EPICS connector from its own connector block.
       Available only where the build profile stood one up; see `Rehearsing
       against a live target`_.

The Virtual Accelerator is a **local physics simulator**, not a digital twin —
it is not synced to any real machine. The OSPREY agent reads and writes it
exactly as it does a real machine; only the backend changes.

The physics behind the channels comes from the profile's ``simulation.models``.
The container builds each simulated model through the engine its record
names. It runs those models together with the behaviour model as one composite.
The shipped lattice engine is pyAT, built on the facility-agnostic ``lume-pyat``
package, over the deck your facility tree stages. A render that simulates
no model answers the same channels from the behaviour model (``texture``) alone, with no physics behind them: a
setpoint holds the value written to it and a readback follows its behaviour. The
two other shipped engines model an injection chain and a device's state
ladder, and any other engine is a plug-in; all are covered in
:ref:`va-serving-your-own-model`.

What channels it serves
=======================

Your project's own. Every ``osprey build`` renders the facility definition
under ``facility/`` into the simulator view, ``build/data/simulator/``,
which the compose file mounts at ``/data/simulator/``.

The container serves the ``channels`` of the view's ``addresses.json``, which
holds every channel address the facility declares. It also serves one
``<code>:SIM:<model>:STATUS`` channel for each simulated model, and the
read-only ``<code>:SIM:<model>:HEARTBEAT``, ``UPTIME`` and ``ENGINEER`` IOC
health channels for every model the simulator view lists. Its ready line in
``docker logs`` prints the count.

Nothing is invented, and no other channel list feeds the set:

- A data mount without the view refuses the boot and names the missing file.
- A facility tree the build cannot render stops in
  ``osprey facility validate``'s own stops before the view is written.

A channel's role, not its address, says what it is. A channel record with
``role: setpoint`` is written, and its readback is the record's ``pair``. A
setpoint that names none is paired by the build with the one readback on the
same device whose signal names the same quantity, else it is its own readback. A
setpoint's ``tolerance``, next to its ``pair``, says how close that readback
must come before a move counts as done. The build stops when the motion the
readback's behaviour states is wider than the tolerance. A channel with no role is a readback.
The address text is the facility's own and is served as it is written: no token
inside it means anything to OSPREY.

A facility whose models wire no channel is served by the behaviour model alone. A
setpoint holds the value written to it, a readback follows its behaviour, and no
physics runs behind either.

Quickstart
==========

The demo stack ships pointed at the Virtual Accelerator and
**already deploys** it. The preset's ``virtual_accelerator:`` block renders a
compose service, so ``osprey up`` brings the Virtual Accelerator up alongside
the rest of the stack. The connector is already talking to it. There is
nothing to enable.

.. code-block:: bash

   osprey up   # brings up the Virtual Accelerator with the rest of the stack
   osprey web         # the agent talks to real Channel Access

``osprey up`` brings up more than the Virtual Accelerator. The preset also
declares a ``va_archiver:`` block, so the deploy stands up the machine's
**archive** next to it: a MongoDB store and a recorder service. The deploy
generates its history before the rest of the stack starts. See `The archive`_ below.

The very first ``osprey up`` that includes the Virtual Accelerator builds its
container image, installing the physics and EPICS serving stack. Expect it to
take several minutes: it is building, not hanging. Later deploys reuse the
image.

If your deployment came from a preset or profile that selects a different
connector, point it at the Virtual Accelerator explicitly:

.. code-block:: bash

   osprey set connector=virtual_accelerator
   osprey build
   osprey up

.. note::

   All three steps matter:

   - ``osprey set`` writes the setting into ``profile.yml``.
   - ``osprey build`` carries it into ``build/``, where each service gets its
     own copy of the rendered config.
   - ``osprey up`` starts what was just rendered.

   Anything already running in a container keeps the old setting until you
   restart it. No image rebuild is involved.

**The archive has to come first.** On a deployment created from the
``demo`` preset the target switch just works. The preset declares where
the archive lives, so the deployment already reads a real store.

A deployment with no archive of its own still reads the mock archiver, which
makes its history up as it is asked for it. On such a deployment the build
**refuses** the profile, and says what to do instead, one of:

- Point ``archiver.type`` at a store this deployment writes
  (``mongodb_archiver`` for the store the preset deploys).
- Keep the simulator in process for an honestly storeless deployment.

`The honesty rule`_ below explains why.

Switching a running deployment
==============================

Those three commands set which control target the deployment **starts** on.
On a deployment that describes more than one control target, a login can also
move between them while it runs. You can rehearse a script against the simulator, then run it on
the machine. The move takes one approval-gated tool call, with no rebuild, no
redeploy and no restart.

There is one control target per login, so a target switch applies to every
session of that login at once. The target switch is recorded: it outlives the conversation that made it, and a
restart adopts it rather than resetting it. See :doc:`switch-control-target`
for the whole workflow:

- the two tools;
- the reachability proof that keeps a failed target switch from stranding a login;
- the posture a move toward the live machine requires;
- what the target switch refuses;
- how Bluesky plans behave while a login is on another target.

Rehearsing against a live target
================================

A deployment usually has nothing to rehearse the real-machine procedure on: the
``epics`` connector points at a facility gateway that may not exist yet, or not
from this laptop. Setting ``virtual_accelerator.standin: true`` in the build
profile gives it a target to rehearse on — a **second** simulator container,
deployed as a control target of its own, ``standin``. The ``demo``
preset ships it on; delete the line to run without it again.

The stand-in is a third control target, not a rewrite of ``live``. It has its own
connector block, and ``control_system.connector.epics`` stays whatever your
facility wrote there — so ``live`` still names your machine while the rehearsal
runs beside it. ``control_target_set standin`` moves your login onto the stand-in;
``control_target_set live`` from there walks the real go-live path, gates and
all.

The two simulator targets run one image over one simulator view, so both
serve the same channels and the same models. Each has its own simulator and
holds an active scenario set of its own, so a write on ``va`` does not show on
the stand-in. The label stays honest:
the banner reads ``Rehearsal — nothing moves`` and the Web Terminal's header
chip reads *Rehearsal*.
:doc:`switch-control-target` has the ritual itself.

**Each simulator target has its own scenarios.** The simulator is ``va``
and the stand-in ``standin``, and each polls a scenario file of
its own. So the stand-in can run a set of errors while the simulator runs the
base scenario, which is what a commissioning rehearsal needs: the model you
correct with on one side, the target that disagrees with it on the other.

- ``osprey sim apply --target standin <names>`` replaces the stand-in's set,
  ``--target va`` the simulator's. Without ``--target`` the command acts on
  the default target when that is one of the two, else on ``va``, and its
  output names the target. A default target of ``standin`` on a deployment
  that runs no stand-in is refused, with ``--target va`` as the fix.
- ``osprey sim list --target standin`` marks the stand-in's active set, and
  ``osprey sim status`` prints the active set of the target it reports on.
- A profile states the start sets with ``simulation.default_scenarios``: a
  list is the start set of both targets, and ``{va: [...], standin: [...]}``
  gives each its own, so ``{standin: [<scenario>]}`` starts a
  scenario on the stand-in alone (:doc:`/reference/configuration/config`).
- The logbook, the stored archive and the example sessions follow the ``va``
  set. A set applied to the stand-in changes its telemetry and nothing stored.
  On a deployment whose own target is the stand-in, that is what a plain
  ``osprey sim apply`` does; ``--target va`` changes the set the stored data
  follows.

Switching targets changes neither set.

.. note::

   Until the targets had sets of their own, both containers read the one
   scenario file, and a deployment rendered then still mounts it into both.
   The split takes effect when the deployment is built again: run
   ``osprey build``, then ``osprey up``. That ``osprey up`` gives a stand-in
   that was already running its own start set, copies nothing, and prints one
   line that names the set it followed and the command that puts it back.
   Until the build, both targets follow the ``va`` set: ``osprey up`` and
   ``osprey sim apply`` say so, and ``--target standin`` is refused with the
   two commands to run.

**The archive belongs to the simulator.** The store this deployment
fills is the simulator's, with or without a stand-in. The recorder samples
the virtual accelerator, and the generated history is the simulator's own.
The stand-in rehearses the facility's real machine and is shown that machine's
past instead --- the ``epics_archiver`` appliance when the deployment names one,
and no archive otherwise. Nothing the stand-in reads is ever written into the
simulator's store, so no target is gated on the archive.
:doc:`switch-control-target` has the whole picture.

.. _va-two-venues:

Two venues
==========

The simulator is one connector type, ``virtual_accelerator``, reached in one of
two venues. Where it runs is a setting under its connector block:

.. code-block:: yaml

   control_system:
     type: virtual_accelerator
     connector:
       virtual_accelerator:
         serving: in_process   # or: container (the default)

- ``container`` --- the simulator's container, serving the facility's channels over
  Channel Access and PVAccess and answering the model RPC. This is the default
  whenever the type is stated, and what the rest of this page describes.
- ``in_process`` --- the same simulator view and composite, run inside the
  process that asks. It needs no Docker, opens no port and serves no Channel
  Access, and it answers no model RPC. The ``hello-world`` preset runs this way.

A config whose ``control_system:`` section states no ``type`` gets the simulator
in process, and its ``serving`` leaf is not read: a section that names nothing
dials nothing. ``serving: in_process`` is refused on a deployment whose own type
is not ``virtual_accelerator``; on such a deployment the ``va`` target runs in
its container. ``served``, the old name of ``container``, is refused.

An environment with no containers to depend on can run the tutorial on the
simulator in process:

.. code-block:: bash

   osprey set config.control_system.connector.virtual_accelerator.serving=in_process
   osprey build
   osprey up

Read one consequence before you do: **plans become browse-only.** The simulator
in process speaks no Channel Access. The queue worker builds its devices over
Channel Access, so a plan started there could not drive a channel. Rather than
let one start and fail, the stack refuses earlier:

- Plans can still be listed, authored, validated and staged into the shared
  draft, but the queue will not hold them.
- Both the panels and the agent report a browse-only deployment, with the
  exact command that flips it back
  (``osprey set config.control_system.connector.virtual_accelerator.serving=container``).

Everything that is not a plan --- channel reads and writes, the archiver, the
Channel Finder --- works as before. The ``epics`` block keeps its production
values throughout.

The archive follows the flip on its own. The store is the simulator's, and the
recorder samples it only while the ``va`` target lands on this deployment's own
served simulator: loopback, on the port ``services.virtual_accelerator.port``
publishes. The simulator in process serves nothing on the network to sample, so
the recorder stops writing and idles. Pointing the ``va`` block's gateways at
another host idles it the same way, and so does taking the simulator out of the
deployment. It re-reads the project's ``config.yml`` every 30 seconds, so a
change takes effect within one poll and no restart or rebuild is involved.
Nothing is deleted --- the history already in the store stays readable, it
simply stops growing, and it ages out under the retention window as usual.
``osprey health`` will report the archive as **stale** once the newest sample is
older than the freshness threshold. Stale is a warning, not an error: it is the
honest answer to "is this archive still being written". Flipping back to
``container`` restarts recording within a poll too.

A stand-in beside the simulator changes none of this: it is never what the
recorder samples.

Connecting to the IOC
=====================

The container serves Channel Access on ``127.0.0.1:5064`` in EPICS name-server
mode. That is the one host-to-container configuration that works reliably across
container runtimes, since broadcast discovery does not cross the container VM
boundary. The project's ``virtual_accelerator`` connector block is configured to
match and sets ``EPICS_CA_NAME_SERVERS`` itself, so no client-side EPICS
environment setup is needed.

What the IOC serves, and how often
==================================

Three settings reach the container through its compose environment rather
than being fixed in the image. Each is a property of the machine you are
standing in for, or of who may alter it, rather than of OSPREY:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Variable
     - What it does
   * - ``VA_TICK_S``
     - Seconds the IOC pauses between two periodic passes, in which it
       republishes the values it reads out of the composite. Set by
       ``simulation.tick_s`` (default ``1.0``), which ``osprey build`` renders
       into the compose file; a project ``.env`` value is not read. Lower it
       for a demo that should look live. A write is answered without waiting
       for a periodic pass to finish.
   * - ``VA_FAST_TICK_S``
     - The fast period: seconds between publications of the readings a model
       serves faster than its passes, such as an injection chain's
       fast current (:ref:`va-injection-chain`). Set by
       ``simulation.fast_tick_s`` (default ``0.1``) in the same way. A
       facility with no such reading publishes nothing at this period.
   * - ``VA_MODEL_WRITE_TOKEN``
     - The credential a write to the model's own variables must present over
       the model RPC (see :doc:`/architecture/virtual-accelerator`). Unset, the
       container refuses every such write; reads need no token. There is no
       default to fall back on --- set it in the deployment's ``.env``.

Either interval is refused at boot if it is not a number, or not greater
than zero, rather than being clamped. A typo therefore shows up in
``docker logs`` instead of quietly changing what the machine looks like.

The simulator in process reads the same two intervals from the rendered config
and tells its subscriptions by the same passes, so a test against it sees what
a monitor on the IOC sees: a subscription to a ``periodic`` channel fires at
the periodic pass, and one to a ``fast`` channel every
``simulation.fast_tick_s``, at a repeated value too, with or without ``evolve``.

.. _how-to-run-scenarios:

Scenarios
=========

A scenario is one way the simulated facility departs from the base scenario. It can
set values in the facility's models, state its errors, shape
the history the archive shows, and add logbook entries that narrate it.

Scenarios give tests, demos and rehearsals a known facility state: an error for
the agent to find, with the archive history and logbook entries that go with
it.

You write each scenario as one YAML file under ``facility/simulation/scenarios/``.
``osprey build`` serves the scenarios from the simulator view under
``build/data/simulator/``. The ``osprey sim`` commands list, apply and report
on them; :ref:`cli-osprey-sim` has their options.

The scenarios the demo ships
----------------------------

The demo preset ships seven scenarios in
``facility/simulation/scenarios/``:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Scenario
     - What it shows
   * - ``nominal``
     - All systems nominal. It carries the background logbook narrative of
       the weeks before the demo.
   * - ``rf-thermal``
     - Three thermal excursions on cavity 1 in the week before an
       investigation. Each is a temperature rise, a reflected-power spike and
       a forward-power trip; the last one is a beam dump. The archive shows
       the excursions. The logbook narrates the dump, the investigation and
       the cooling repair. Cavity 1 reads 26.5 degC live, and cavity 2 shows
       one minor excursion for contrast.
   * - ``rf-thermal-live``
     - Live thermal wander on cavity 1, for correlation plots. One slow
       shared driver moves its temperature, tuner, reflected and forward
       power together, each with its own noise. It adds no archived history.
       It does not compose with ``rf-thermal``, which writes the same
       channels.
   * - ``vacuum-burst``
     - A vacuum burst in one sector with a correlated beam-current drop at
       14:32:08 local time, recurring daily in the archive.
   * - ``bpm-polarity``
     - BPM 17 reports an inverted reading in both planes. No single channel
       is out of range; the error shows only as an orbit correction that does
       not converge.
   * - ``orm-dual-error``
     - The BPM 17 inversion and corrector HCM01 at half its nominal gain at
       once, both visible only through an orbit-response measurement.
   * - ``demo-history``
     - Three past agent sessions (a sector-7 beam loss, an approved corrector
       nudge, an orbit review), with the archive events and logbook entries
       behind them.

The preset starts a fresh deployment in ``rf-thermal`` and ``demo-history``,
as the profile key ``simulation.default_scenarios`` names (see
:doc:`/reference/configuration/config`).

A scenario's sessions are laid down by a deployment's first deploy, from its
default set, and by every ``osprey sim apply`` on ``va``. An apply replaces the
past sessions earlier scenarios laid down with the ones the applied set states:
a set without ``demo-history`` leaves none. Sessions the operators started are
kept. The Web Terminal lays the new ones down when it next lists sessions; a
session still open goes at a later listing, once nothing holds it.

A session's plots are drawn from the simulator's models, whose engines are
installed in the Virtual Accelerator's image, so that deploy draws them in a
one-shot job in that image. The job needs nothing running and no stored archive.
A deployment that runs no Virtual Accelerator container (the simulator served in
process) has ``osprey up`` build the image if the host does not hold it.

Apply a scenario
----------------

Applying a scenario makes it part of the *active set*: the scenarios the
simulated facility shows now. ``nominal`` is always in the active set.

.. warning::

   ``osprey sim apply`` deletes every entry in the ARIEL logbook, including
   entries you or the agent wrote since the last apply, and reseeds the
   logbook from the active scenarios. A logbook that holds entries ingested
   from a facility logbook is left as it is, and the command says so. It also
   rebuilds the stored archive, deleting every sample recorded from the
   running simulator, and replaces the past sessions of earlier scenarios. The
   command asks before the purge and before rebuilding an archive that holds data,
   unless you pass ``--yes``.
   To leave the stores and the past sessions untouched, pass ``--no-seed``.

To put the simulator into the ``vacuum-burst`` scenario, run these
commands in order:

.. code-block:: bash

   osprey sim list
   osprey sim apply vacuum-burst
   osprey sim status

#. List the scenarios with ``osprey sim list``. The list marks the active set
   with ``*`` and says which scenarios carry a logbook narrative.
#. Apply the scenario with ``osprey sim apply vacuum-burst``. The command
   replaces the active set with the names you give it, plus ``nominal``. It
   then purges and reseeds the logbook, rebuilds the archive and replaces the
   past sessions. A stored archive has to be up for that rebuild (``osprey
   up``). Live values, history and narrative now tell one story. Errors the
   set states on a model this deployment does not simulate have no effect; the
   command names them.
#. Check the simulator with ``osprey sim status``. It shows each
   simulated model's status and the log it writes, and names the models the
   facility declares that this deployment does not run. It names again what
   the active set states that has no effect.

Two scenarios conflict when both change the same channel, the same field of an
error on a channel or an element, or the same driver. Two
scenarios that state different fields of one error compose, such as a
``polarity`` and an ``offset`` on one reading, and so do an override, a
``noise`` or a ``couple`` beside an error on one channel. A set that holds a conflict is refused
before anything is written, and the refusal names what both change. Archive
events never conflict: events of several scenarios on one channel combine, so
``[vacuum-burst, rf-thermal]`` composes.

What an apply does to the running simulator
-------------------------------------------

``osprey sim apply <scenario>`` works the same in both venues (`Two venues`_).
It writes the project's ``var/agent_data/simulation/active_scenarios`` file
(``var/agent_data/simulation/standin/active_scenarios`` for the stand-in's set),
and the simulator re-reads the file on its next pass (``simulation.tick_s``,
1 s by default). The simulator then starts again at the new set's start
state, in both venues: every model is rebuilt and every client write is
dropped. Applying the set that is already active does the same.

To return to the start state without changing the set, run
``osprey sim reset`` (``--target standin`` for the stand-in). It keeps the set
and its apply time and touches nothing stored; see :ref:`cli-osprey-sim`.

In a container, the simulator's container mounts two directories:

- the render's data root, ``build/data``: read-only, holding the simulator view
  the build writes, rebuilt on every ``osprey build``;
- the scenario state directory, ``var/agent_data/simulation``: written by
  ``osprey sim apply`` while the system runs. The stand-in's container mounts
  its own, the ``standin/`` directory inside it.

Both mounts are automatic for the deployed service.

Hold readings still
-------------------

Every facility has a scenario named ``still`` that stills every float
reading: the reading serves without drift, couplings or noise. Run
``osprey sim apply still``. For a deployment that should start still, set
``simulation.default_scenarios: [still]``.

A scenario file may define its own ``still``, which replaces the built-in one.
``still`` composes with overrides and errors. It is refused beside a scenario
that sets the same reading's ``noise`` or ``couple``.

``still`` holds in both venues.

Write a scenario
----------------

To add a scenario to your facility:

#. Create ``facility/simulation/scenarios/<name>.yaml``. The file name is the
   scenario name.
#. Add the keys the scenario needs, from :ref:`reference-scenario-files`.
   Every key is optional.
#. If a logbook entry has attachments, put the files in the folder
   ``facility/simulation/scenarios/<name>/`` beside the scenario file.
#. Check the sources with ``osprey facility validate``, which writes nothing.
   An address, model or key the facility does not have stops the check, and
   the error names the file.
#. Run ``osprey build``. The new scenario appears in ``osprey sim list``.

.. _va-serving-your-own-model:

Serving your facility's own model
=================================

To version the model with the other machine facts apart from any one
deployment, keep them in a :doc:`machine repository <machine-repository>`;
``facility/`` in this section is then its machine root.

.. toctree::
   :hidden:

   machine-repository
   engine-packages

A pyAT lattice
--------------

#. Stage the deck in the facility tree as ``facility/simulation/decks/<model>.json``.
#. Name it in the model's record in ``facility/simulation/models.yaml``, with the
   ``wiring`` that ties each wired quantity and its channels to an element
   of the deck:

   .. code-block:: yaml

      - name: <model>
        engine: pyat
        deck: simulation/decks/<model>.json

``osprey build`` copies the deck into the simulator view as
``decks/<model>.json``, and the container builds the model from that copy when
``simulation.models`` serves it. No code and no image are involved.

.. _va-rf-setpoints:

RF setpoints
------------

A wiring record on a cavity element sets one of three cavity attributes, in
pyAT's words: ``Frequency`` (Hz), ``Voltage`` (V) and ``TimeLag`` (m). Each is
a setpoint written through the record's calibration, and a channel under
the record's ``reads`` reads it back. With
invented addresses, for a ring whose RF wavelength is 0.6 m:

.. code-block:: yaml

   - name: RING
     engine: pyat
     deck: simulation/decks/RING.json
     wiring:
       - inputs: [{address: RING:RF:FREQ:SP}]
         element: CAV
         engine: {attribute: Frequency}
         calibration: {curve: {linear: {gain: 1.0e6, offset: 0.0}}}  # MHz
       - inputs: [{address: RING:RF:VOLT:SP}]
         reads: [{address: RING:RF:VOLT:RB}]
         element: CAV
         engine: {attribute: Voltage}
         calibration: {curve: {linear: {gain: 1.0e6, offset: 0.0}}}  # MV
       - inputs: [{address: RING:RF:PHASE:SP}]
         element: CAV
         engine: {attribute: TimeLag}
         calibration: {curve: {linear: {gain: 1.6667e-3, offset: 0.0}}}  # deg

- **Phase is a calibration.** pyAT states a cavity's phase as a time lag, the
  length by which the cavity's wave lags the reference particle. One RF
  wavelength is 360 degrees, so a phase setpoint in degrees is a linear curve
  of gain ``wavelength / 360``.
- **Several cavities.** A record naming ``slices`` writes every cavity it
  lists. A frequency or a time lag lands in full on each. A voltage lands
  times the slice's ``weight``, so a setpoint that is the total over two
  cavities states ``weight: 0.5`` on each.
- **The RF switch.** On a turn-by-turn ring (:ref:`va-turn-by-turn`) the
  ``rf_switch`` and a voltage setpoint work together: the setpoint reads what
  was commanded whether the RF is on or off, a voltage written while the RF
  is off is delivered when it is switched on, and a voltage of ``0`` is not
  a switched-off RF.

Each RF setpoint carries one error (:ref:`scenario-errors`), in the
setpoint's own unit: ``cal_offset`` on a frequency (a frequency offset) and on
a time lag (a phase offset), ``cal_factor`` on a voltage (a scale error). The
cavity gets the faulty value; the setpoint and its readback show what was
commanded.

.. code-block:: yaml

   errors:
     channels:
       RING:RF:PHASE:SP: {cal_offset: 30.0}
       RING:RF:VOLT:SP: {cal_factor: 1.02}
       RING:RF:FREQ:SP: {cal_offset: 1.0e-4}

.. _va-radiation:

A radiating ring
----------------

A pyAT deck radiates through the pass methods of its elements. A deck that
states radiating pass methods is tracked as written. For a deck that does
not, the model's ``pyat`` settings can switch radiation on:

.. code-block:: yaml

   - name: RING
     engine: pyat
     deck: simulation/decks/RING.json
     settings:
       pyat:
         radiation: true

With ``radiation: true`` every bend, quadrupole, sextupole, octupole,
multipole and wiggler of the model's copy of the deck gets its radiating
pass method. The cavities and the deck file stay as they are. The key is a
``true`` or ``false``; absent or ``false`` leaves the deck's own pass methods,
so it does not strip a deck that already radiates. A ``single_pass`` model
refuses ``true``.

What changes:

- The beam loses energy in every magnet and the cavity makes it up. The
  closed orbit is the six-dimensional one at the synchronous phase, where
  the cavity returns the energy lost per turn, and it carries the small
  horizontal sawtooth of an energy that falls between cavities.
- The orbit readings, the optics and the response matrix are those of the
  radiating ring. Tracked motion is damped. The radiation is the mean energy
  loss, without quantum excitation: a tracked bunch does not grow to an
  equilibrium size.
- A voltage below the energy loss per turn leaves no closed orbit. A ring
  takes the write that brings it there, as a supply takes its set point: the
  setting reads what was written, the orbit and optics readings read NaN
  with the undefined alarm, and the model's status channel carries the
  reason. The next write that gives the ring a closed orbit clears all
  three. Only a start state with no closed orbit is refused, at the build of
  a ring that is not turn-by-turn (:ref:`va-turn-by-turn`). A turn-by-turn
  ring tracks its bunch from the launch with or without a closed orbit, so
  its status stays ``ok``: only its orbit and optics readings carry the
  alarm, and its turn-by-turn readings are served as ever.
- With the RF off on a turn-by-turn ring, a tracked bunch loses the energy
  loss per turn every turn. It moves inwards by the dispersion times the
  relative energy lost, and it is lost where that reaches a declared
  aperture.
- A closed-orbit solve costs several times that of the same deck without
  radiation; tracking a shot costs about the same.

.. _va-injection-chain:

An injection chain
------------------

A lattice answers a corrector write, but nothing in it injects. Software that
fills the machine --- a fill script, or a facility's own bucket-loading IOC
run unmodified beside the simulator --- asks for a shot and then watches
counters, charges and the stored current step. The shipped ``injection``
engine gives it an injector to ask. It models no beam dynamics and needs no
deck: the model record's ``settings`` and ``wiring`` are the whole chain, and
each address is a channel the facility declares. With invented addresses:

.. code-block:: yaml

   - name: INJECTOR
     engine: injection
     settings:
       injection:
         cycle:
           period_s: 2.0   # one cycle every 2 s
           width_s: 0.4    # the cycle signal stays high for 0.4 s
         stages: [transport, storage]
         current_per_charge: 1.5
     wiring:
       - inputs: [{address: INJ:REQ}]
         engine: {signal: request}
       - inputs: [{address: INJ:SRC:Q:SP}]
         engine: {signal: parameter, quantity: charge, start: 1.0}
       - inputs: [{address: INJ:TL:EFF:SP}]
         engine: {signal: parameter, quantity: efficiency, stage: 0, start: 0.9}
       - inputs: [{address: INJ:STORE:EFF:SP}]
         engine: {signal: parameter, quantity: efficiency, stage: 1, start: 0.7}
       - inputs: [{address: INJ:STORE:I:SP}]
         engine: {signal: parameter, quantity: current, start: 10.0}
       - reads: [{address: INJ:SHOTS}]
         engine: {signal: counter, offset_s: 0.02}
       - reads: [{address: INJ:TL:Q}]
         engine: {signal: charge, offset_s: 0.05, stage: 0}
       - reads: [{address: INJ:STORE:EFF}]
         engine: {signal: efficiency, offset_s: 0.08, stage: 1}
       - reads: [{address: INJ:STORE:I}]
         engine: {signal: current, offset_s: 0.1}
       - reads: [{address: INJ:STORE:I:FAST}]
         engine: {signal: current_fast}
       - reads: [{address: INJ:CYCLE}]
         engine: {signal: busy}

A client write of ``INJ:REQ`` starts one shot; a request while a shot is in
flight is ignored. Each wiring record's ``signal`` says what the shot does to
its channel:

- ``parameter``: a setpoint of the chain, starting at ``start``. Its
  ``quantity`` is ``charge``, the source charge per shot; ``efficiency``, that
  of the stage at index ``stage`` of ``stages``; or ``current``, the stored
  current.
- ``counter``, ``charge`` and ``efficiency``: readings the shot steps
  ``offset_s`` seconds after its request. A counter adds one. A charge shows
  the charge after the stage at index ``stage``, the source charge times
  every efficiency up to that stage's, and an efficiency shows that stage's.
- ``current``: the stored current, which the shot raises at ``offset_s`` by
  the final charge times ``current_per_charge``. Nothing saturates or decays
  it.
- ``current_fast``: the stored current again, published at the fast period
  (`What the IOC serves, and how often`_). Either current reading may state a
  ``scale``: ``{signal: current_fast, scale: 0.001}`` reads a stored current
  in mA as A.
- ``busy``: the cycle signal, high for ``width_s`` every ``period_s`` whether
  or not a shot runs.

**What blocks a stage.** A screen or a stopper driven into the path stops
the beam there. Each of the model's ``inputs`` names a channel the chain does
not wire (another model's record, or one no model wires, which a scenario or
a client sets), the ``stage`` it blocks by its index in ``stages``, and, as
``blocked_while``, a label or a number:

.. code-block:: yaml

   - name: INJECTOR
     engine: injection
     inputs:
       - {address: INJ:TL:SCREEN:POSITION, engine: {stage: 1, blocked_while: In}}
       - {address: INJ:TL:STOPPER:OPEN, engine: {stage: 1, blocked_while: 0}}

A shot that starts while any of a stage's channels reads that value passes no
charge through the stage. The stage's ``efficiency`` reading and its
``charge`` read 0 for that shot, so does the charge after every later stage,
and the stored current does not rise; the counters step as on any shot, and
the stages before it read as usual. The efficiency setpoint keeps its value
and acts again on the first shot that starts unblocked. Like the parameters,
a block is latched when the shot starts: a channel that changes during a shot
shows in the next one. A value the channel never reads blocks nothing, and a
chain that states no such input runs as before.

What scenarios and channel faults do to a chain is in
:ref:`scenario-channel-faults`.

.. _va-in-process-evolve:

**Shots in process.** Shots run in the container. The simulator in process
holds every time-driven model still unless it is asked otherwise: the chain
serves its start values and a request starts nothing. A connector block that
states ``evolve: true`` runs those models in process too:

.. code-block:: yaml

   control_system:
     type: virtual_accelerator
     connector:
       virtual_accelerator:
         serving: in_process
         evolve: true

A request write then takes a shot. Every read and write advances the models
to the clock, and a subscription to a channel a shot steps fires at the timed
pass of the step, as a Channel Access monitor does on the container. Tracking
a ring's shot runs inside the read, write or pass that reaches it, and holds
the process's event loop for its length.

The setting is for a test that drives one backend with no container
(:doc:`/how-to/apps/build-your-own-app`), and it has a limit the container
does not have. What a shot changed lives in the one connector that took the
request. Connectors on one render share the setpoints written, never a shot's
outcome:

- another connector, in the same process or another, does not see the shot;
- a connector that takes up another's writes, at its connect or after the
  other writes, starts its models again from their start state and puts every
  written setpoint back as a held value. A request among them reads as
  written and starts no shot, so a shot is never taken twice.

A deployment whose sessions span processes serves the simulator from its
container, which always runs its time-driven models; the build refuses
``evolve`` and ``response_delay_ms`` there, and under the stand-in's block.

A waveform whose behaviour states ``stream`` is posted at its rate in the container,
and in process with ``evolve: true``. In process without it, it holds its
value, a subscription to it fires when the value changes, and a channel that
``counts`` it reads 0. One whose behaviour states ``frame`` reads there the
picture of the grid point of its rate before the read.

.. _va-state-ladder:

A device state its commands set
-------------------------------

A power supply or an RF station is switched by commands: a press of *Standby*
or *On* takes it to that state, and status bits show how far up it is. A
screen that draws those commands needs something behind them that answers a
press. The shipped ``ladder`` engine is that: a device whose state is one
rung of an ordered ladder. Like the injection chain it needs no deck. With
invented addresses:

.. code-block:: yaml

   - name: SUPPLY
     engine: ladder
     settings:
       ladder:
         rungs: ["off", standby, ready, run]   # lowest first
         bits: cumulative
         start: standby
     inputs:
       - {address: PS:MODE, engine: {refused_while: Local}}
       - {address: PS:PERMIT, engine: {refused_while: 0}}
     wiring:
       - inputs: [{address: PS:OFF:CMD}]
         engine: {rung: "off", signal: command}
       - inputs: [{address: PS:STANDBY:CMD}]
         engine: {rung: standby, signal: command}
       - reads: [{address: PS:STANDBY:ON}]
         engine: {rung: standby, signal: state}
       - reads: [{address: PS:READY:ON}]
         engine: {rung: ready, signal: state}
       - inputs: [{address: PS:RUN:CMD}]
         engine: {rung: run, signal: command}
       - reads: [{address: PS:RUN:ON}]
         engine: {rung: run, signal: state}

The settings state the ladder:

- ``rungs``: the rungs' names, lowest first. Quote a name YAML reads as true
  or false, such as ``"off"``.
- ``bits``: how the state bits follow the rung. Under ``cumulative`` the bit
  of the rung the device is on and of every rung below reads 1, as on a device
  that reports *standby reached*, *ready reached*, *running*. Under
  ``one_of`` only the bit of the rung it is on reads 1.
- ``start``: the rung the device is on when the simulator boots or is reset.
  Without it the device starts below the lowest rung, with no bit set.

Each wiring record names its ``rung`` and its ``signal``:

- ``command``: a client write of a non-zero value takes the device to the
  rung. The channel then reads what was written.
- ``state``: the rung's bit, 1 or 0.

A rung has one of each at most. One with a command and no state has no bit:
above, a press of ``PS:OFF:CMD`` clears every bit. One with a state and no
command is reached only on the way to a higher rung: a press of
``PS:RUN:CMD`` sets ``PS:READY:ON`` too.

**What refuses a press.** A device ignores its commands while it is under
local control or a permit is down. Each of the model's ``inputs`` names a
channel the ladder does not wire (another model's record, or one no model
wires, which a scenario or a client sets) and, as ``refused_while``, a label
or a number. While any of them reads that value a press does nothing; the
command still reads what was written. A value the channel never reads refuses
nothing.

Only a client's write is a press. A scenario's override of a command, a
restore and a replayed write put the value back and move nothing, and a
simulator in process answers a press only when it evolves
(:ref:`Shots in process <va-in-process-evolve>`).

.. _va-turn-by-turn:

Turn-by-turn data from an injection chain
-----------------------------------------

A first-turn steering or injection-tuning tool arms a ring's monitors, waits
for a shot, and reads each monitor's turn-by-turn arrays. A ``pyat`` ring
serves those arrays when its settings state a ``turn_by_turn`` block and it
reads the shot from an injection chain through model inputs. The chain stays
the only source of shots: the ring tracks a bunch through its deck each time
the chain's shot counter rises.

.. raw:: html
   :file: ../../_diagrams/va-turn-by-turn.html

**The chain.** Wire a charge after the last stage and a shot counter that
steps after it, so each shot's delivery carries that shot's charge. To the
chain of :ref:`va-injection-chain`, add:

.. code-block:: yaml

   - reads: [{address: INJ:STORE:Q}]
     engine: {signal: charge, offset_s: 0.05, stage: 1}
   - reads: [{address: INJ:STORE:SHOTS}]
     engine: {signal: counter, offset_s: 0.06}

A counter whose ``offset_s`` is not larger than the charge's makes each shot
carry the previous shot's charge. To fill from an empty ring, start the
chain's ``current`` parameter at ``0`` and give its channel a limits band that
holds ``0``.

**The ring.** With invented addresses, and one monitor shown:

.. code-block:: yaml

   - name: RING
     engine: pyat
     deck: simulation/decks/RING.json
     settings:
       pyat:
         solve: periodic
         turn_by_turn:
           injection_element: INJ_POINT
           turns: 250
           trigger_sample: 10
           particles: 16
           launch: {x: 0.001, y: -0.0005}
           aperture: {x: 0.004, y: 0.004}
     inputs:
       - {address: INJ:STORE:SHOTS, engine: {signal: shot}}
       - {address: INJ:STORE:Q, engine: {signal: charge}}
       - {address: INJ:STORE:I, engine: {signal: stored_current}}
     wiring:
       - inputs: [{address: RING:RF:ON}]
         engine: {signal: rf_switch}
       - inputs: [{address: RING:TBT:PILOT}]
         engine: {signal: pilot_tone}
       - inputs: [{address: RING:TBT:ATTEN}]
         engine: {signal: stored}
       - reads: [{address: RING:TBT:TURNS}]
         engine: {signal: turns_tracked}
       - reads: [{address: RING:TBT:SURVIVED}]
         engine: {signal: turns_survived}
       - reads: [{address: RING:TBT:REACHED}]
         engine: {signal: monitors_reached}
       - reads: [{address: RING:TBT:STATUS}]
         engine: {signal: shot_status}
       - inputs: [{address: RING:BPM1:ARM}]
         element: BPM1
         engine: {signal: arm}
       - reads: [{address: RING:BPM1:ARMED}]
         element: BPM1
         engine: {signal: armed}
       - reads: [{address: RING:BPM1:TBT:X}]
         element: BPM1
         engine: {signal: turn_x}
       - reads: [{address: RING:BPM1:TBT:Y}]
         element: BPM1
         engine: {signal: turn_y}
       - reads: [{address: RING:BPM1:TBT:SUM}]
         element: BPM1
         engine: {signal: turn_sum}

Each input's ``signal`` says what the ring reads from the chain: ``shot``,
the counter whose rise is a shot; ``charge``, the shot's charge; and
``stored_current``, the current already stored. Declare all three: without
``shot`` no shot is taken, without ``charge`` every shot carries zero charge,
and without ``stored_current`` there is no stored beam. A record with a
``signal`` is served as the model holds it and states no ``calibration``; one
that does stops the build. Each wiring record's ``signal``:

- ``arm``: a monitor's arm setting. Wire one per monitor, naming its
  monitor ``element``.
- ``armed``: whether that monitor waits for a shot.
- ``armed_word``: the same flag as one bit of a status word, for a monitor
  whose machine shows it so. The engine block states the ``bit`` beside the
  signal, ``0`` to ``30``, and may state a ``background``, the whole number
  the other bits read, ``0`` when it states none:
  ``engine: {signal: armed_word, bit: 3, background: 2}`` reads ``10`` while
  armed and ``2`` otherwise.
- ``record_count``: how many shots that monitor recorded since the start or
  the last reset; see *Arming* below.
- ``turn_x``, ``turn_y``, ``turn_sum``: the monitor's arrays, positions in
  metres (or the unit ``position_scale`` states) and the sum signal.
- ``turns_tracked``, ``turns_survived``, ``monitors_reached``,
  ``shot_status``: the ring's read-outs of its last shot, each optional; see
  *The shot's outcome* below. They name no element.
- ``element_charge``: the charge the last shot brought to its ``element``, as
  a charge monitor or a toroid reads it: the shot's charge times the share of
  the bunch alive at the element's entrance on the first turn, in the unit of
  the ``charge`` input. The element is any the deck holds exactly once, a
  marker for one, and several records may name one. It starts at ``0``; see
  *Charge along the way* below.
- ``rf_switch``: ``0`` sets every cavity's voltage to zero, anything else
  restores the voltages the cavities had, or the one a voltage setpoint
  (:ref:`va-rf-setpoints`) commanded meanwhile. It starts at ``1`` and names
  no element.
- ``pilot_tone``: non-zero turns the pilot tone on. It starts at ``0`` and
  names no element.
- ``stored``: a setting that holds what is written and drives no physics,
  for an attenuation or a mode the software sets; it may name an element.
- ``offset_x``, ``offset_px``, ``offset_y``, ``offset_py``, ``offset_delta``,
  ``offset_ct``: a static injection error, added to that coordinate of
  ``launch`` for every shot. Each starts at ``0`` and names no element.
- ``mismatch_x``, ``mismatch_y``: the factor on the arriving beta function
  of that plane. Each starts at the block's ``mismatch`` and names no
  element.
- ``pulsed_kick``: the setting of a pulsed magnet, which kicks a shot at
  its ``element`` on the first turns only. It starts at its ``start``, ``0``
  when it states none; see *Pulsed magnets* below.
- ``shot_turns``: the turns a shot tracks, a whole number from ``1`` to the
  block's ``turns``, as a BPM's acquisition length is set per shot. It
  starts at its ``start``, the block's ``turns`` when it states none, and
  names no element. The arrays keep their ``samples``: after the last
  tracked turn they read the beam as that turn left it, and
  ``turns_tracked`` reads the turns of the last shot. Any other value sets
  no shot up (``shot_status`` reads it). Without the record every shot
  tracks the block's ``turns``.
- ``shot_fault``: a setting no machine has, which makes its ``element`` miss
  the next shots. It starts at ``0``; see *Rehearsing a missed shot* below.
- ``delivery_delay``: a setting no machine has, the seconds from a shot to its
  arrays, ``0`` to ``60``. It starts at ``0`` and names no element; see
  *Rehearsing a late delivery* below.

Declare ``arm``, ``rf_switch``, ``pilot_tone``, ``stored``, ``offset_*``,
``mismatch_*``, ``pulsed_kick``, ``shot_turns``, ``shot_fault`` and ``delivery_delay``
channels ``role: setpoint``, and each array
``value_type: waveform`` with ``shape: [<samples>]``, here
``[260]``. Every other record is a float, and some may have the type of the
machine's own channel instead:

- ``arm`` may be a ``value_type: bool`` with its ``options``, say
  ``[Disarm, Arm]``. It then takes a label, a boolean, ``0`` or ``1`` and
  reads a label, and its limits record states ``writable: true`` and no
  range.
- ``armed``, ``armed_word``, ``record_count`` and the shot's read-outs may be
  a ``value_type: int``.

**A failed model.** A float channel of a model that failed reads NaN. A whole
number or a label cannot, so it keeps the last value read, or ``0`` where none
was; the arrays keep the last shot; and a write to ``arm`` is still confirmed.
A whole-number ``armed`` may therefore read ``0`` over the arrays of an older
shot, and nothing in the value says so. The alarm does: every channel of the
model then carries severity ``3`` (invalid) and status ``UDF``.

**The settings.** Only ``injection_element`` is required:

.. list-table::
   :header-rows: 1
   :widths: 25 20 55

   * - Key
     - Default
     - What it sets
   * - ``injection_element``
     - required
     - The deck element a shot starts at; the deck holds it exactly once. On
       a line (``solve: single_pass``) it is the deck's first element, or the
       build stops: a bunch launched further on would wrap around from the
       line's end to the monitors upstream of it.
   * - ``turns``
     - ``250``; ``1`` on a line
     - Turns tracked per shot, a whole number of at least 1. On a line
       (``solve: single_pass``) the build stops on any other number than
       ``1``: the bunch passes it once, and a second turn would send it in
       again from the line's end. ``samples`` states a longer record.
   * - ``trigger_sample``
     - ``10``
     - Samples before injected turn 1, a whole number of at least 0.
   * - ``samples``
     - ``trigger_sample + turns``
     - Samples of every turn array, a whole number of at least
       ``trigger_sample + turns``. State it where the machine's buffer is
       longer than the turns worth tracking.
   * - ``particles``
     - ``16``
     - Particles tracked per shot.
   * - ``processes``
     - ``1``
     - Processes a shot's particles are tracked on, a whole number of at
       least 1. A shot of many particles over many turns keeps one core busy
       for seconds; on more processes its time falls almost in step. No more
       are used than there are particles.
   * - ``launch``
     - all ``0``
     - The bunch centroid at injection: ``x``, ``px``, ``y``, ``py``,
       ``delta``, ``ct``, each signed.
   * - ``emittance_x``, ``emittance_y``, ``sigma_delta``, ``sigma_z``
     - ``0``
     - The bunch's size: emittances in metre-radians, relative energy
       spread, bunch length in metres. All zero, every particle starts at
       ``launch``.
   * - ``twiss``
     - the ring's own
     - The optics the bunch arrives with: ``beta: [x, y]`` in metres,
       ``alpha: [x, y]`` and ``dispersion: [x, px, y, py]``. A key left out
       is the ring's periodic value at ``injection_element``.
   * - ``mismatch``
     - ``{x: 1, y: 1}``
     - A factor above 0 on the arriving beta function of each plane.
   * - ``jitter``
     - ``{x: 5.0e-5, y: 3.0e-5}``
     - The shot-to-shot centroid jitter's sigma per coordinate: ``x``,
       ``px``, ``y``, ``py``, ``delta``, ``ct``, in ``launch``'s units. A
       coordinate left out is ``0``, but for ``x`` and ``y``.
   * - ``aperture``
     - none
     - The ring's aperture, ``{x, y, shape}``: ``elliptical`` (the default)
       or ``rectangular``, with ``x`` and ``y`` both required, each a positive
       half-axis in metres. A rectangle may state a plane as a ``[low, high]``
       pair of limits instead. Set on every element with a length.
   * - ``apertures``
     - none
     - The apertures of single elements, a list of items read in order; see
       *Apertures per element* below.
   * - ``pickup``
     - none
     - The button pickup of every monitor of the ring; see *Button pickups*
       below. Unstated, a monitor reads the beam position as it is.
   * - ``pickups``
     - none
     - The pickups of single monitors, a list of items read in order; see
       *Button pickups* below.
   * - ``levels``
     - none
     - The known signal levels of single monitors, a list of items: the base
       value of a monitor's sum gain and of its button gains; see *Known
       levels* below. Unstated, every base is ``1``.
   * - ``sum_per_charge``
     - ``1.0``
     - Sum per unit of the shot's charge.
   * - ``sum_per_stored``
     - ``1.0``
     - Sum per unit of stored current.
   * - ``sum_floor``
     - ``0.0``
     - The lowest sum a sample reads.
   * - ``position_noise``
     - ``1.0e-5``
     - Position noise sigma, metres.
   * - ``sum_noise``
     - ``0.0``
     - Sum noise sigma.
   * - ``floor_noise``
     - ``1.0e-3``
     - Position noise sigma where the sum is at the floor, metres.
   * - ``position_scale``
     - ``1.0``
     - Units of a position array per metre, a number above 0, for a machine
       whose buffers hold another unit: ``1.0e9`` serves nanometres. It is the
       last factor on ``turn_x`` and ``turn_y``; every setting here, and every
       read-out error, stays in metres.
   * - ``tone_period``
     - ``10``
     - Samples between pilot-tone spikes, a whole number of at least 1.
   * - ``tone_amplitude``
     - ``1.0``
     - Pilot-tone spike size.

Every number but ``launch``, ``alpha`` and ``dispersion`` in ``twiss``, and a
rectangle's limits is finite and not negative; an unknown key, also inside
``launch``, ``jitter``, ``twiss``, ``mismatch``, ``aperture``, an
``apertures`` item, ``pickup``, a ``pickups`` item or a ``levels`` item, stops the build. The apertures decide when an RF-off bunch
is lost; they are the facility's to calibrate.

**Apertures per element.** A vacuum chamber is not one pipe: it narrows in the
bends and opens to one side at a septum. ``aperture`` states the ring's
chamber, and each ``apertures`` item states the chamber of the elements it
selects, in the same ``shape``, ``x`` and ``y``:

.. code-block:: yaml

   - name: RING
     settings:
       pyat:
         turn_by_turn:
           injection_element: INJ_POINT
           aperture: {x: 0.012, y: 0.012}
           apertures:
             - {class: Dipole, x: 0.018, y: 0.005}
             - {s: [3.2, 9.6], x: 0.020, y: 0.005}
             - {element: SEPT, shape: rectangular, x: [-0.020, 0.006], y: 0.010}

An item selects by exactly one key:

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Key
     - The elements it selects
   * - ``class``
     - Every element of that pyAT class, subclasses included, that has a
       length: ``Dipole``, ``Quadrupole``, ``Sextupole``, ``Drift``.
   * - ``element``
     - Every deck element of that name, also one without a length.
   * - ``s``
     - ``[from, to]`` in metres from the deck's first element: every element
       with a length whose midpoint lies in the range.

An element takes the last item that selects it, and the ring's ``aperture``
where no item does, so the list reads from general to specific. With no
``aperture``, an element no item selects keeps what the deck states. An item
that selects nothing in the deck stops the build, as does a class pyAT does
not have or a range that ends beyond the deck.

The tracker checks an aperture at the element's entrance and exit, in the
element's own frame. So the chamber moves and rolls with an element a scenario
misaligns: a quadrupole displaced by 1 mm carries its opening 1 mm with it. An
element that takes no misalignment keeps its chamber on the design axis; a drift
is one unless ``error_elements`` declares it. A cavity checks no aperture; state
the chamber of the drifts beside it.

**The injected beam.** A shot launches one bunch in six dimensions, in
pyAT's coordinates: ``x`` and ``y`` in metres, ``px`` and ``py`` in radians,
``delta`` the relative momentum offset and ``ct`` the path lag in metres. A
phase of the RF is a ``ct``: one degree is the RF wavelength over 360.

- **Where it starts.** The centroid is ``launch``, plus the static error the
  ``offset_*`` records hold, plus the shot's jitter.
- **Its jitter.** Each coordinate moves by its ``jitter`` sigma times a
  normal draw keyed on the model and the shot number: the same shot launches
  the same bunch in every run, and no two shots launch alike.
- **Its shape.** The particles are a fixed Gaussian shape of the stated
  emittances, energy spread and bunch length, placed at normal quantiles and
  never drawn at random: 16 particles reach about 1.9 sigma and 400 about
  3 sigma. A long bunch and a wide energy spread make
  the turn-by-turn signal decohere within fewer turns.
- **Its optics.** The shape is matched to the ring's periodic optics at
  ``injection_element`` unless ``twiss`` states the optics the beam arrives
  with. ``mismatch`` multiplies the beta function of a plane and keeps its
  ``alpha`` and the emittance: at ``2`` the bunch is ``sqrt(2)`` wider in
  position and as much narrower in angle, and its size beats turn by turn. A
  ``mismatch_x`` or ``mismatch_y`` record holds the factor in place of the
  block's. With ``beta``, ``alpha`` and ``dispersion`` all stated, no periodic
  optics are solved: a ring whose errors leave it no closed orbit still
  tracks the shot, and one that leaves a key to the ring fails it.

Wire the static error and the mismatch as simulation-only setpoints. A
scenario's ``overrides`` then state one machine's injection error, and a
client moves it while the ring is served:

.. code-block:: yaml

   - name: RING
     settings:
       pyat:
         turn_by_turn:
           injection_element: INJ_POINT
           emittance_x: 2.0e-8
           emittance_y: 2.0e-9
           sigma_delta: 1.0e-3
           sigma_z: 0.01
           jitter: {x: 5.0e-5, px: 5.0e-6, y: 3.0e-5, py: 2.0e-6, delta: 1.0e-4, ct: 2.0e-4}
           mismatch: {x: 1.0, y: 1.0}
     wiring:
       - inputs: [{address: SIM:RING:INJ:OFFSET:X}]
         engine: {signal: offset_x}
       - inputs: [{address: SIM:RING:INJ:OFFSET:PX}]
         engine: {signal: offset_px}
       - inputs: [{address: SIM:RING:INJ:MISMATCH:X}]
         engine: {signal: mismatch_x}

.. code-block:: yaml

   # facility/simulation/scenarios/injection-error.yaml
   overrides:
     SIM:RING:INJ:OFFSET:X: 4.0e-4
     SIM:RING:INJ:OFFSET:PX: -8.0e-5
     SIM:RING:INJ:MISMATCH:X: 1.5

The engine draws no static error: a random draw is the scenario author's to
make and write down, as for magnet errors. A ``mismatch`` record written
``0`` or below fails the next shots as any failed tracking does, until it is
written above ``0`` again. The trajectory response matrix is computed from
the block alone, so it starts at ``launch`` without the records' offsets.

**Pulsed magnets.** An injection kicker or a pulsed septum acts on the
arriving bunch and is off again before the stored beam would notice it. A
``pulsed_kick`` record is its setting: the shot is kicked at the record's
``element`` by what the record holds, and the closed orbit never is. Its
engine block states, beside the signal:

- ``plane``: ``x`` or ``y``, required.
- ``scale``: the radians one unit of the record is worth, ``1`` by default.
  It is the magnet's calibration, and its sign the kick's direction.
- ``pulse``: the share of the kick the bunch meets on each turn, from the
  first; ``[1.0]`` by default, a pulse shorter than one revolution. A
  kicker still at 30 % when the bunch returns is ``[1.0, 0.3]``. The turns
  after the last get no kick.
- ``start``: the kicker's setting when the ring boots or is reset, in the
  record's own unit; ``0`` by default. A ring whose injected bunch only
  passes its first turn with the kicker on needs it: without one every shot
  is lost from boot. It is the magnet's designed setting and part of the
  model: a write or an active scenario's value replaces it, and ``scale``
  makes it the kick as it does a written value.

.. code-block:: yaml

   - name: RING
     wiring:
       - inputs: [{address: SIM:RING:INJ:KICKER:VOLTAGE}]
         element: INJ_KICKER
         engine: {signal: pulsed_kick, plane: x, scale: -2.0e-7, pulse: [1.0], start: 4500.0}

The element is one the deck's tracking gives a kick angle to: a corrector, or
a magnet with a length such as a quadrupole of zero strength. A drift or a
marker stops the build. The kick adds to whatever kick angle the element
holds. A bunch launched off axis with the kicker at the value that puts it on
axis is the off-axis injection scheme: state the launch in the block and the
kicker's value as its ``start``, and the ring injects that way from boot. The
trajectory response matrix is computed with every pulsed magnet at its
``start``, never at a written value or a scenario's, just as it uses the
block's ``launch`` and ignores the ``offset_*`` records. When no pulsed magnet
states a ``start``, the response matrix is computed without pulsed kicks.

**The arrays.** Each array holds ``trigger_sample + turns`` samples, or the
block's ``samples`` where it states more. The
samples before ``trigger_sample`` see the stored beam only, and injected
turn 1 sits at index ``trigger_sample``. The samples after the last tracked
turn are not tracked: they read the beam as that turn left it, the same share
alive at the same place, each with its own noise. On a line, a model whose
settings state ``solve: single_pass``, the bunch has left by then and they
read no beam. The tracking starts at the injection
element, so a monitor upstream of it reads the end of each turn. The sum is
the shot's charge times the share of the bunch still alive times
``sum_per_charge``, plus, with the RF on, the stored current held before the
shot times ``sum_per_stored``, the whole times the monitor's own sum gain
(its known level times its error), plus noise, floored at ``sum_floor``. Positions
are the sum-weighted mix of the stored beam, at zero, and the bunch's
centroid, plus ``position_noise``; where the sum is at the floor they are
``floor_noise``.

A monitor reads that position through its own read-out errors: the
``offset``, ``gain``, ``polarity`` and ``noise`` a scenario states on the
monitor's orbit reading under ``errors.channels``, and the ``roll`` it states
on the monitor's device under ``errors.devices``, act on its ``turn_x`` and
``turn_y`` arrays too, in the orbit reading's order: the
roll turns the (x, y) pair, then the offset is subtracted, the polarity
applied, the noise added and the gain multiplied in. An error is stated once,
in the unit the orbit reading publishes, and is converted to the arrays'
metres through that reading's calibration; a monitor with no orbit reading
wired has no error to state, roll included. None of them reaches the sum, and a sample with
no beam reads ``floor_noise`` alone. The model's trajectory response, below, is
the deck's and shows no read-out error, as its orbit response shows none.

The sum has one error of its own, the monitor's sum gain: ``gain`` on the
monitor's ``turn_sum`` record, ``1`` when unstated and between 0.1 and 10.
It multiplies what that monitor's sum reads of the beam, the injected bunch
and the stored beam alike, before the sum's noise and floor, so two monitors
read one charge in the ratio of their gains while ``sum_noise`` keeps its
width on both. The ring's ``sum_per_charge`` and ``sum_per_stored`` stay the
scale of a monitor with a gain of 1. The positions never read the sum gain:
their sum-weighted mix, and the test for where there is beam to read, use the
sum of a monitor with a gain of 1. A scenario states it per monitor:

.. code-block:: yaml

   errors:
     channels:
       SIM:RING:BPM01:TBT:SUM: {gain: 0.93}
       SIM:RING:BPM02:TBT:SUM: {gain: 1.08}

As an error of the running model its name is
``SIM:RING:BPM01:TBT:SUM/gain``. Where two records read one monitor's sum,
the first carries the gain. A ``turn_sum`` record takes no other error field,
and a ``turn_x`` or ``turn_y`` record none at all.

**Known levels.** Part of what a monitor's sum reads is no error. The
attenuation of its cables and the coupling of its pickup are properties of
the machine as built, known before there is beam, and the same whatever
errors a scenario adds. A model states them with its settings, under
``levels`` of the turn-by-turn block:

.. code-block:: yaml

   settings:
     pyat:
       turn_by_turn:
         pickup: {shape: round, radius: 0.016, buttons: [45, 135, 225, 315], ...}
         levels:
           - {elements: [BPM01], sum: 0.861, buttons: 0.945}
           - {elements: [BPM02], sum: 0.912, buttons: [0.95, 0.94, 0.95, 0.94]}
           - {elements: [BPM03, BPM04], sum: 0.951}

Each item names its monitors' deck elements under ``elements`` and states
``sum``, ``buttons`` or both. ``sum`` is the base value of the monitor's sum
gain. ``buttons`` is the base value of its button gains: one number for
every button, or one number per button in the pickup's button order. A base
left out is ``1``.

A monitor reads the beam with the base times the error: its sum gain is
``sum`` times the error ``gain``, and the gain of button ``n`` is its base
times the error ``button_<n>``. The errors keep their names, their identity
of ``1`` and their bounds, so a scenario states a deviation from the known
level and not the level itself: on a monitor with ``sum: 0.861`` an error
``gain`` of ``1.04`` reads the beam sum times 0.895. A dead button is the
error ``0``, whatever its base.

A level is part of the model and no error. It is there with no scenario
active and under every scenario set, ``osprey sim apply`` does not change
it, and it is not in the error roster. It changes with the model's settings,
when the deployment is built again.

The build stops ``engine-invalid``, naming the model, on a ``levels`` item
that names no element of the deck or an element no turn array is wired to,
names a monitor that an earlier item names, states neither ``sum`` nor
``buttons``, states a level that is not a finite number above 0, states
``buttons`` for a monitor with no pickup, or states a list of another length
than the monitor's pickup has buttons.

**Button pickups.** A real monitor does not measure a position. It has
buttons on the chamber wall, each reads more of a beam that is closer to it,
and the electronics form the sum and the two positions from the button
signals. Both therefore depend on where the beam is: the sum is not the same
for one charge everywhere in the chamber, and a position far from the centre
reads short of the true one. A monitor that states a pickup is read that way.
A monitor that states none reads as described above, to the last bit.

.. code-block:: yaml

   - name: RING
     settings:
       pyat:
         turn_by_turn:
           injection_element: INJ_POINT
           pickup:
             shape: round
             radius: 0.016
             buttons: [45, 135, 225, 315]
             half_width: 14
             x: {plus: [1, 4], minus: [2, 3]}
             y: {plus: [1, 2], minus: [3, 4]}
           pickups:
             - elements: [BPM07, BPM08]
               shape: table
               table: pickups/flat-chamber.json
               buttons: 4
               interpolation: bicubic
               x: {plus: [1, 4], minus: [2, 3], scale: 0.0125}
               y: {plus: [1, 2], minus: [3, 4]}

``pickup`` is the pickup of every monitor of the ring. Each ``pickups`` item
states one in the same words and names its monitors' deck elements under
``elements``; a monitor takes the last item that names it, and the ring's
``pickup`` where none does. A pickup has one of two shapes:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Key
     - Meaning
   * - ``shape: round``
     - Buttons on a round pipe.
   * - ``radius``
     - The pipe's radius in metres, above 0.
   * - ``buttons``
     - The centre angle of each button in degrees, counterclockwise from the
       positive x axis, looking along the beam; two buttons or more. Their
       order numbers them from 1.
   * - ``half_width`` or ``diameter``
     - The buttons' size, exactly one of the two: the angular half-width in
       degrees, above 0 and at most 90, or the diameter in metres. A diameter
       is read as an arc of that width along the wall, a half-width of
       ``diameter / (2 * radius)`` radians.
   * - ``shape: table``
     - Each button's response on a grid, computed outside OSPREY, for a
       chamber that is not round.
   * - ``table``
     - The table's JSON file, relative to the directory of the model's deck.
       It may sit anywhere in the facility tree: a render copies it beside
       its copy of the deck, as ``decks/<model>.<file name>``.
   * - ``buttons``
     - How many buttons the table holds, two or more.
   * - ``interpolation``
     - ``bilinear`` (the default) or ``bicubic``, how the table is read
       between its grid points.

Both shapes state the electronics' difference over sum, one map per plane:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Key
     - Meaning
   * - ``x.plus``, ``x.minus``
     - The numbers of the buttons that add to and subtract from the
       horizontal difference. Both lists are required; a button is in at most
       one of them.
   * - ``x.scale``
     - The horizontal reading per unit of difference over sum, in metres.
       Unstated, it is the scale that makes the reading exact to first order
       at the centre, computed from the geometry or, for a table, from the
       table's slope at the centre.
   * - ``y.plus``, ``y.minus``, ``y.scale``
     - The same for the vertical reading.

A round pickup's button reads the wall image charge of the beam averaged over
its arc. For a button at angle :math:`\varphi` of half-width :math:`\delta`
on a pipe of radius :math:`a`, and a beam at :math:`(r, \theta)`, that is

.. math::

   1 + 2 \sum_{n \ge 1} \left(\frac{r}{a}\right)^{n}
   \cos\bigl(n(\theta - \varphi)\bigr)\,
   \frac{\sin n\delta}{n\delta} ,

which OSPREY evaluates in closed form, with no truncation. Four buttons at
45 degrees to the axes so read a sum that is larger for a beam displaced
towards a button and smaller for one displaced along an axis, by an amount
that grows with the fourth power of the displacement. A beam at or beyond
99.9 % of the radius is read at that share of it, in its own direction.

A table is a JSON map of three keys. ``x`` and ``y`` are the grid, in metres:
each two or more values, increasing in equal steps, with 0 inside their
range. ``buttons`` holds one array per button, each ``len(y)`` rows of
``len(x)`` responses, none negative; row ``j``, column ``i`` is the response
to a beam at ``(x[i], y[j])``. Only the ratios matter: the table is divided
by the sum of its responses at the centre, which must be above 0. A beam
outside the grid is read at the grid's edge, plane by plane, so make the grid
as wide as the chamber.

.. code-block:: json

   {"x": [-0.002, 0.0, 0.002],
    "y": [-0.001, 0.0, 0.001],
    "buttons": [[[0.91, 1.0, 1.10], [0.95, 1.05, 1.16], [1.0, 1.10, 1.22]],
                [[1.10, 1.0, 0.91], [1.16, 1.05, 0.95], [1.22, 1.10, 1.0]],
                [[1.22, 1.10, 1.0], [1.16, 1.05, 0.95], [1.10, 1.0, 0.91]],
                [[1.0, 1.10, 1.22], [0.95, 1.05, 1.16], [0.91, 1.0, 1.10]]]}

With a pickup stated, a monitor's three arrays are formed in this order:

1. The injected weight of a sample is the shot's charge times the share of
   the bunch alive times ``sum_per_charge``; the stored weight is, with the
   RF on, the stored current times ``sum_per_stored``.
2. Each button's signal is its gain (its known level times its error) times
   the sum of the injected weight
   times its response at the bunch's centroid and the stored weight times its
   response at zero. The injected bunch and the stored beam so add at the
   buttons, not as two positions.
3. The beam sum is the sum of the button signals. A position is the plane's
   ``scale`` times its ``plus`` buttons minus its ``minus`` buttons, over the
   beam sum.
4. There is beam to read where that beam sum, button gains included and the
   monitor's sum gain not, exceeds ``sum_floor``.
5. The positions take ``position_noise``, then the monitor's read-out
   errors, ``floor_noise`` where there is no beam, and the pilot tone, as
   without a pickup.
6. The sum array is the beam sum times the monitor's sum gain (its known
   level times its error), plus
   ``sum_noise``, floored at ``sum_floor``, plus the pilot tone, as without
   a pickup.

The responses to a centred beam sum to 1, so a centred beam on buttons of
gain 1 reads the sum it reads without a pickup; the two agree to floating-
point rounding, not bit for bit.

Each button has a gain of its own, an error on the monitor's ``turn_sum``
record beside the sum gain: ``button_1`` to ``button_<N>``, ``1`` when
unstated and between 0 and 10. A facility states the button gains it knows
of its pickups as ``levels`` of the model, above, and a scenario weakens or
kills a button:

.. code-block:: yaml

   errors:
     channels:
       SIM:RING:BPM01:TBT:SUM: {button_1: 0.95}
       SIM:RING:BPM02:TBT:SUM: {button_3: 0.0, gain: 1.08}

Uneven buttons show as an offset in both positions with no offset stated: a
button that is weaker by a small share :math:`d` moves each plane it adds to
by about ``-scale * d / N`` for ``N`` buttons, and each plane it subtracts
from by as much the other way. With every button at 0 the monitor reads no
beam. As an error of the running model the name is
``SIM:RING:BPM01:TBT:SUM/button_1``. A monitor with no pickup carries no
button gain, and one with a pickup but no ``turn_sum`` record wired has none
to state.

The limits of the model:

- OSPREY serves the raw difference over sum times the scale, as the
  electronics do. It applies no linearisation; a correction polynomial is the
  reading application's.
- The buttons read the bunch at its centroid, not particle by particle, so a
  bunch as wide as the chamber reads as a point.
- The stored beam is read at zero, not at its closed orbit.
- A monitor's ``roll`` error turns the pair of readings, as before; it does
  not turn the buttons.
- The orbit readings of the same monitor do not use the pickup: they read the
  closed orbit as it is, through the monitor's read-out errors alone.
- The trajectory response, below, is the deck's and shows no pickup.

With the pilot tone on, every sample whose index is a
multiple of ``tone_period`` carries a spike in all three arrays. The noise is
keyed on the record's address, the shot and the sample, so a shot reads the
same in every run.

**Arming.**

- Arming is per monitor. A client write of a non-zero ``arm`` arms it, ``0``
  disarms it, and arming an armed monitor changes nothing. ``arm`` reads back
  what was written; ``armed`` is the state.
- A restore, a scenario's start state and a write a ``stuck`` or
  ``disconnected`` fault holds never arm.
- A shot reaches the armed monitors only. Their arrays and the shot's
  read-outs are posted, then their ``armed`` drops to ``0``; every other monitor keeps
  its arrays. ``armed_word`` changes with ``armed``, and ``record_count``
  rises by one in the same step, so it too tells that the arrays are served. A
  shot that could not be tracked is a record of zeros and is counted. A shot
  with no monitor armed changes nothing, unless the model
  wires an ``element_charge``; see *Charge along the way* below.
- While the model is healthy, ``armed`` drops to ``0`` only after the shot's
  arrays are served, on Channel Access and PVAccess both, so a client may time
  a shot on ``armed``, on the word or on the count. None is a guarantee by
  its value alone: the client also checks the channel's alarm, and takes no
  arrays at severity ``3``, for a failed model may read ``0`` as well (*A
  failed model* above). A shot that arrives before the drop finds those
  monitors unarmed. With a ``delivery_delay`` above ``0`` this does not
  hold, on purpose: ``armed`` at ``0`` then says the shot was captured, and the
  count alone that the arrays are served; see *Rehearsing a late delivery* below.
- A reset or a scenario change returns every monitor to unarmed, every array
  to zeros and every read-out of the shot to ``0``, and is not mistaken for a
  shot.

**Shots.**

- One pass sees one delivery and tracks at most once. A counter that rose by
  more than one between two passes tracks once, with the latest charge. A
  counter that falls is not a shot.
- A zero-charge shot is still a shot: the arrays read the floor, the noise
  and any stored beam, and ``armed`` drops.
- A shot that is not tracked leaves the armed monitors' arrays at zeros and
  ``turns_tracked`` at ``0``; ``armed`` still drops and the ring keeps
  serving. ``shot_status`` says why, below.
- With the RF off the ring has no closed orbit: its orbit readings read NaN
  and its settings stay writable. The stored beam adds nothing to the sum, so
  the samples before the trigger read the floor, and a bunch with declared
  apertures is lost within some hundred turns. On a radiating ring
  (:ref:`va-radiation`) it also loses energy every turn.

**Charge along the way.** A model that wires an ``element_charge`` record
tracks every shot, also one no monitor is armed for, because a charge monitor
needs no arming. Every tracked shot posts each of these records, also at an
unchanged value, so a client can tell a new shot by the time stamp. A shot
that could not be tracked, ``shot_status`` ``2`` or ``3``, measured nothing:
the record keeps its value and is not posted. A shot no monitor is armed for
posts the shot's read-outs too, ``turns_survived`` and ``monitors_reached`` at
``0``, and changes no array. The record holds the shot's charge without noise,
and its element gets no error of its own from being read. A shot no monitor is
armed for is tracked for its first turn alone, the turn the charge is read on.

**Rehearsing a missed shot.** A ``shot_fault`` record exists in the simulator
only; say so in the channel's description. It names a monitor, or an element
whose ``element_charge`` is read, and every shot reads the value it holds then:

.. list-table::
   :header-rows: 1
   :widths: 10 45 45

   * - Value
     - An armed monitor
     - An element's charge
   * - ``0``
     - Takes the shot.
     - Takes the shot.
   * - ``1``
     - Is not triggered: it stays armed, is not in the shot, and no read-out
       of the shot counts it.
     - Keeps its value and is not posted.
   * - ``2``
     - Is triggered and delivers nothing: its flag and word clear as after any
       shot, its arrays and its ``record_count`` stay, and the read-outs of the
       shot count it.
     - Keeps its value and is not posted.

A write of any other value is refused, and ``osprey build`` stops on a scenario
that states one. On a monitor whose charge is read too the fault holds for
both. Other elements read the shot as without it, and a shot that triggers no
monitor is tracked only if the model wires an ``element_charge``.

**Rehearsing a late delivery.** The ``delivery_delay`` record exists in the
simulator only; say so in the channel's description. Every shot reads the value
it holds then. Above ``0``, a shot goes in three steps, each posted before the
next one:

1. At the shot, ``armed`` and ``armed_word`` clear, and the shot's read-outs
   and every ``element_charge`` are posted. The arrays still hold the shot
   before.
2. After the delay, the arrays are posted, with the time of their delivery and
   not of the shot.
3. ``record_count`` rises.

The delay runs from the shot, and the first step is posted when the tracking
is done, so a client sees the delay less the tracking time (*Cost* below).
Choose it longer than that time; if it is shorter, the arrays follow at once,
still in this order.

A monitor may be armed again from the first step on, and stays armed. Until
its count was posted it takes no new shot: one that arrives leaves it armed,
passes it by and does not count it. A shot that could not be tracked delivers
its zeros late too. A reset or a scenario change drops what waits. A write
outside ``0`` to ``60`` is refused, and ``osprey build`` stops on a scenario
that states such a value. With a ``shot_fault`` of ``2`` nothing is ever
delivered. At ``0`` a shot is served as *Arming* above says, and an ``arm``
written between the shot and the post of its arrays is lost.

**The shot's outcome.** Four records of the ring, posted with the arrays, say
what became of the last shot that was tracked. All are ``0`` at
the start and after a reset.

- ``turns_tracked``: the turns the shot was tracked for: the block's
  ``turns`` for a tracked shot, whatever became of the beam, ``1`` for one
  tracked for an element's charge alone, and ``0`` for a shot that was not
  tracked. It does not say the beam survived.
- ``turns_survived``: the last turn on which at least one particle was alive
  at the last monitor, counting turns from 1. The last monitor is, of the
  monitors that read the shot, the one the beam meets last on its way round
  from the injection element. ``0`` is a beam that never reached it; the
  block's ``turns`` is a beam still there at the end. A lost particle stays
  lost, so the beam reached that monitor on every turn up to this one.
- ``monitors_reached``: how many of the monitors that read the shot saw at
  least one particle alive on the first turn. The beam meets them in ring
  order from the injection element, so with ``turns_survived`` at ``0`` the
  beam was lost between the monitor of that number and the next.
- ``shot_status``: how the shot ended.

  .. list-table::
     :header-rows: 1
     :widths: 10 90

     * - Value
       - Meaning
     * - ``0``
       - No shot since the start or the last reset.
     * - ``1``
       - Tracked and read out. The beam may still be lost: read
         ``turns_survived`` and ``monitors_reached``.
     * - ``2``
       - Not set up: the bunch could not be built from the ring's state and
         settings, so nothing was tracked. A mismatch factor that is not above
         ``0`` does this, and so does a bunch to match to the ring's own optics
         (a ``twiss`` block that leaves a function out) on a ring that has no
         periodic optics just then. The reason is logged as a warning.
     * - ``3``
       - An unexpected error in the tracking or the read-out: a defect, not
         the beam. It is logged as an error with its traceback.

With ``2`` and ``3`` the arrays are zeros and the other three records ``0``.
Both are logged under ``simulation_turn_by_turn``, naming the model and the
shot. All four count over the monitors that read the shot: arm every monitor
to have them speak for the whole ring.

**Cost.** Tracking runs on the serving loop, about 0.5 s for 16 particles
over 250 turns and 34 s for 1000 particles on a ring of 72 monitors: roughly
0.13 ms per particle and turn, growing with the deck. Apertures per element
add nothing measurable to it: the tracker checks every element's opening
either way. During it a read
answers at once with the last posted value; a write, a model RPC call and a
response-matrix request wait until it ends and are then served, never
refused. A client timeout shorter than the tracking is the client's.

**Refusals.** ``osprey build`` stops the ring when the block or a record is
malformed: a missing or repeated ``injection_element``, a value out of range,
an unknown key, more than one turn on a line or a shot that starts beyond its
first element, a turn record on a ring without the block, a monitor record
without a monitor ``element``, a ring record naming one, a setting not wired
for write, an array that is not a waveform of the block's samples, any other
turn record of a type its signal does not take, a status word with no ``bit``
or with a ``background`` that sets it, a second ``delivery_delay`` or ``shot_turns``, a
``shot_turns`` whose ``start`` is not from ``1`` to the block's ``turns``, a second
``shot_fault`` on an element or one on an element no shot is read at, and an
input whose
``engine`` is not one ``{signal: ...}`` the ring reads. The model fails to
build, with the text in its status channel, when an ``rf_switch`` is wired
over a deck with no RF cavity. The container refuses to start when an array
is larger than the configuration's ``max_array_bytes``, naming the channel and
both sizes. A sample counts as Channel Access carries it: 8 bytes for a
waveform of a float ``element_type``, which is every waveform that states
none, and of ``uint32``; 4 bytes for ``uint16`` and ``int32``; 2 for
``int16``; 1 for ``uint8`` and ``int8``.

**The response matrix.** ``model_response_matrix`` takes ``kind``, in the
Python executor tool (:doc:`/reference/contracts/python-executor`) and in
``osprey.apps.sdk``: ``orbit`` (the default) or ``trajectory``. The
trajectory response is the first-turn response of one particle, without
jitter, from ``launch`` through the declared apertures. Its rows are the
monitors' ``turn_x`` and ``turn_y`` records, in metres whatever the arrays'
``position_scale``, and in the order the bunch meets them; every row and column carries its position, the
lattice element index counted from ``injection_element``. A monitor wiring
neither record has no row. It is computed from the deck and settings, not
from served state, and only a ring with the block that wires such a record
answers it. A corrector whose kicked particle
is lost before a monitor has no column; the tool's ``missing`` and the SDK's
``unsolved`` name it with where the particle was lost. When the particle is
lost with no corrector stepped, every corrector is named and the matrix has
no column. An engine whose ``response_matrix`` takes no ``kind`` answers the
orbit response alone and refuses any other kind.

**What is not modelled.** The ring's capture or loss does not feed back into
the chain's stored current; the stored current neither decays nor
saturates; there is one bunch, no fill pattern; no bunch cleaning, tune scan,
beam-based alignment or RF frequency correction. In process a ring takes a
shot only on a connector that states ``evolve: true``
(:ref:`Shots in process <va-in-process-evolve>`); without it every delivery
is a baseline, so no shot is taken and the arrays stay zeros.

Another backend
---------------

An engine OSPREY does not ship is an engine plug-in, and the machine declares
the package that carries it. The engine runs inside the virtual accelerator's
image, both when ``osprey build`` checks the facility tree and while the
container serves; OSPREY never installs it into the Python ``osprey`` itself
runs in. The shipped ``osprey.simulation.engines.pyat`` is the reference
implementation of the contract. The OSPREY repository carries two engine
packages a machine can declare this way, a PyORBIT engine for a linac and a
dt4acc engine for a storage ring: :doc:`engine-packages`.

1. Write the engine module to the contract
   ``osprey_connectors.simulation.engines.EnginePlugin`` states;
   ``osprey.simulation.engines.pyat`` implements it. Its ``build`` returns the
   ``LUMEModel`` serving the model's wiring over its deck.
2. Register it under the ``osprey_connectors.simulation.engines`` entry-point
   group in your package's metadata:

   .. code-block:: toml

      [project.entry-points."osprey_connectors.simulation.engines"]
      my_engine = "my_facility.engine"

3. Declare the package in the machine's ``simulation/engines.yaml`` -- as a
   source directory in the tree, a wheel in the tree, or one exact pin from
   the package index. ``osprey build`` installs it into the image it builds
   for the virtual accelerator.
4. Name the engine in the model's record: ``engine: my_engine``.

The declaration's forms, its compiled dependencies and what the build refuses
are in :ref:`machine-repository-engine-packages`. A model on a declared engine
is served by the container, not in process: ``osprey build`` refuses
``serving: in_process`` for it.

An image you name yourself (``services.virtual_accelerator.image`` or
``OSPREY_VA_IMAGE``, :ref:`deployment-image-overrides`) is never built or
changed by OSPREY, so it has to carry every declared engine; ``osprey build``
and ``osprey up`` refuse one that does not and name the missing engine.

Write limits
============

Channels with a record in ``facility/limits.yaml`` carry a min/max range,
and a write outside that range is rejected before it reaches the IOC; an
in-range write goes through. The write switch's positions apply
unchanged — the Virtual Accelerator connector inherits the same write-safety
wiring as the EPICS connector. The simulator refuses an out-of-range write
itself too, one made with limits checking off or from a Channel Access client.

Write to the simulator without arming the machine
-------------------------------------------------

Writes are decided per login and per control target, and this is the page where that
matters most. The tier key says how far a login may write:

.. code-block:: yaml

   control_system:
     writes: asked         # never | asked | allowed; silence is never

The tier is target-blind. Which target a write reaches is the person's own
write switch, set per target from the
:ref:`control-target chip <web-terminal-session-posture>`, and every target
starts off. Arm the simulator and leave the real machine off. The same write
tool that moves the simulator is then refused on the machine after a target switch
(:doc:`switch-control-target`). That takes no config edit and no rebuild. The
rule is on :ref:`write-safety-config`.

.. note::

   The limits posture is a separate decision, and it is per connector type in
   the same way. ``control_system.limits_checking`` is the pair a type inherits
   when it says nothing about itself; a ``limits_checking`` block under a type's
   ``connector:`` entry answers for that type instead.

   .. code-block:: yaml

      control_system:
        limits_checking:
          enabled: true          # the pair every type inherits: only channels
          mode: exclusive        # in the limits file can be written
        connector:
          virtual_accelerator:
            limits_checking:
              enabled: true      # ... and on the simulator alone a channel
              mode: optional     # with no record is written with no limits

   That is the shape ``config.yml`` ends up in; write it in the build profile's
   ``config:`` block as flat dotted keys. A per-type block replaces the inherited pair as a *whole*: nothing is
   borrowed from the deployment-wide block, so both settings have to be written
   out. A block stating one of them alone is refused by ``osprey build`` and
   ``osprey validate``, naming the one that is missing. The limits database
   itself stays deployment-wide — the build renders one limits database from
   ``facility/limits.yaml`` for every target, and a per-type block does
   not take a path.

   With the pair above, a write to the simulator is still checked against the
   ranges the records in ``facility/limits.yaml`` give. What changes is
   that a channel with *no* record is allowed through on the simulator, and
   refused on the live machine and the stand-in. That strict
   posture is what a target switch to ``live`` or the stand-in requires, and
   rehearsing it is what the stand-in is for. See `Rehearsing against a live
   target`_.

The archive
===========

A simulated facility still needs somewhere to keep what its channels did, and the
stack deploys one. ``osprey up`` brings up two more containers beside the
Virtual Accelerator:

- **the store** — a MongoDB service (``archiver-mongodb`` on the deployment's
  network, published on host port 10801 at the default port base, set by the
  profile's ``va_archiver.port_host``; see :ref:`reference-ports-layout`). It
  holds one collection of timestamped samples. Every channel the facility
  declares is recorded under its own address, an EPICS field name (``.RBV``)
  included, and waveform channels are kept in a sibling collection (see
  `Waveform channels`_);
- **the recorder** — a small service that reads the running simulator on a fixed
  cadence and writes what answered into that collection.

The project's archiver connector (``archiver.type: mongodb_archiver``) reads
history back out of the same collection, so what the agent plots is what the
deployment recorded.

.. raw:: html
   :file: ../../_diagrams/va-archive-loop.html

What history is there
---------------------

Two halves of one timeline, and the deploy makes both true before you ask
anything of them.

**Generated history.** The first deploy writes a series for every channel the
simulator serves, covering the whole retention window. At the shipped defaults
that window is **30 days back**. The most recent **48 hours** are sampled every
10 seconds and the rest every 60.

The values come from the same models the running simulator reads. Each
channel's history is built around its start value, with excursions scaled to
that channel's own noise. The only events in it are those the active scenarios
state.

Writing it takes a minute or two on a first deploy. The deploy says so as it
goes, every 15 seconds or so ("generating history: N documents written across N
channels"). When it finishes, it reports the span and the document count. Later
deploys check the archive against the knobs now in force and write nothing when
it already covers them.

Every generated value is read from the simulator's models, and their engines
are installed in the Virtual Accelerator's image. So ``osprey up`` writes the
history in a one-shot job in that image. ``osprey sim apply`` rebuilds the archive
through the same job, and needs the store up to do it. The rebuild generates
the history again under the applied set, up to the apply time, and deletes the
recorded history: after an apply, everything in the archive is the set's.

**Recorded history.** From then on the recorder samples the simulator every
10 seconds and stores what answered. A setpoint you write is readable out of the
archive within about half a minute. A channel that did not answer contributes
nothing — a gap in the archive is the honest record of a channel that was not
answering, never a value carried forward.

The join between the two is meant to be invisible. Generated samples and recorded
samples land on the same timestamps and around the same start values. Where the
generated history ends and recording begins there is noise, not a step an operator would
rightly chase.

**With a stand-in deployed, this is still the simulator's archive.** The generated
history is the simulator's over its active set, and the recorder
samples the virtual accelerator. The stand-in is shown the facility's own
archive instead, and never this store. See `Rehearsing against a live target`_.

Retention is enforced by the store itself. Dense samples expire after the hot
span and the coarse ones after the retention window, so a long-running
deployment stays bounded rather than growing forever. The collection is
zstd-compressed; the project's end-to-end test budgets the store at under
2 GiB on disk at these defaults.

.. note::

   Every number in this section is a knob in the build profile's ``va_archiver:`` block —
   ``retention_days``, ``hot_span_hours``, the cadences — not a constant in the
   code. Changing one is a profile edit and a rebuild; the next
   ``osprey up`` notices the archive no longer describes what the profile
   asks for and generates its history again. See :doc:`../build-profiles`.

Waveform channels
-----------------

A waveform channel — one whose value is a whole trace, such as a septum's
current pulse — is archived beside the scalars, not among them:

- **its own collection.** Traces live in a sibling collection named after the
  scalar one with ``_waveforms`` appended (``<collection>_waveforms``). It
  holds one document per channel per instant, the trace stored whole as a list
  of floats.
- **one trace a minute.** The generated history and the recorder both keep a waveform at
  the tail cadence: **every 60 seconds** at the shipped defaults
  (``tail_cadence_sec``). Neither writes one at the 10-second scalar cadence, so
  the hot span holds no denser waveform history than the rest of the window. The
  build requires the recorder's tail cadence (``recorder_tail_cadence_sec``)
  to equal the generated history's, so both are on one grid.
  ``waveform_reduced_cadence_sec`` archives a waveform stored as block means
  less often than that; see :ref:`va-archive-waveform-cadence`.
- **raw reads only.** The archiver connector returns a waveform channel's value
  as ``list[float]``, every stored trace in range, unbinned. Raw is the only
  processing defined for a waveform; asking for an average, a min/max or any
  other aggregation of one is refused with an error naming the channel.
- **a budget per read.** ``archiver_read`` never bins a waveform channel; it
  returns every trace in range at the channel's stored cadence and counts the
  points. One read may return at most **32,000** waveform points summed over
  every trace of every waveform channel requested — an hour of one 500-point
  trace a minute fits. A read over the budget is refused before anything is
  built, with a hint to narrow the window or read fewer waveform channels at
  once. Scalar samples do not count against it.

The EPICS archiver connector does not support arrays: reading a waveform PV
through it is refused with ``Waveform PVs not supported``. Waveform history is
only available from the store this stack deploys.

.. _va-archive-waveform-size:

Large waveforms
~~~~~~~~~~~~~~~

The store holds a trace as one document, and one document holds at most
1,000,000 elements. Three keys of the ``va_archiver:`` block say what the
archive does with a large waveform, an image for example. The first two say
which waveform is large and whether it is archived:

.. code-block:: yaml

   va_archiver:
     waveform_max_elements: 500000   # largest waveform archived as it is
     waveform_oversize: omit         # a larger one: omit | downsample

``waveform_max_elements`` is the most elements a waveform may have to be
archived as it is. The default is 500,000, half of what one document holds, and
the build refuses a value above 1,000,000. ``waveform_oversize`` says what
happens to a larger waveform:

- ``omit`` (the default) leaves the channel out of the archive. The simulator
  still serves it; it has no history.
- ``downsample`` stores the channel as block means.

The generated history and the recorder follow the same rule, so the history is the same on
both sides of the first deploy. Neither mode is silent: ``osprey build``, the
archive job's log and the recorder's log each name every such channel with its
size, the limit and, for a reduced one, the factors:

.. code-block:: text

   waveform CAM:image (1,442,820 elements, shape [1038, 1390]) is above va_archiver.waveform_max_elements (500,000) and is archived as block means: factors [2, 2], stored shape [519, 695], 360,705 elements (va_archiver.waveform_oversize: downsample)

**How small a reduced waveform is.** The third key states it:

.. code-block:: yaml

   va_archiver:
     waveform_oversize: downsample
     waveform_reduced_elements: 16000   # block means of at most this many elements

``waveform_reduced_elements`` is the most elements the block means of a
waveform above ``waveform_max_elements`` may have. Left out, it is
``waveform_max_elements`` itself: a reduced waveform is then as large as a
whole one may be. It takes no value above ``waveform_max_elements``. The limit
says which waveform is reduced, and this key says to what; a waveform at the
limit or below is archived whole whatever this key says. At the default limit
and 16,000 here, an image of 1038 x 1390 pixels is archived as 104 x 139 block
means, and a trace of 131,072 elements is archived as it is. Under ``omit``
the key changes nothing.

**How a waveform is reduced.** The channel's ``shape`` is cut into blocks of
the same length along every axis, and each block is stored as the mean of its
elements. The block length is the smallest that brings the result to
``waveform_reduced_elements`` or below, so the stored trace is the largest one
of the channel's proportions that fits. Where the length of an axis is not a multiple of the block length,
the last block of that axis is shorter and its mean is taken over the elements
it has: nothing is dropped and nothing is counted twice. An axis shorter than
the block length becomes one block. A one-dimensional waveform is reduced the
same way along its one axis. The means are stored as 64-bit floats whatever the
channel's ``element_type``, because the mean of integers is seldom an integer;
a float holds it without rounding.

**What a reader sees.** A reduced document states its reduction, and every read
passes it on in place of the live channel's shape:

.. code-block:: json

   {"shape": [1038, 1390], "stored_shape": [519, 695], "factors": [2, 2], "values": "mean"}

``shape`` is the live channel's shape, ``stored_shape`` the shape of each
returned trace (flat, row-major), ``factors`` the block length along each axis.
The archiver connector's ``get_data`` returns it in the frame's
``attrs["waveform_reductions"]``, by channel. ``archiver_read`` returns it as
``reduction`` in the channel's summary entry and in its series in the data
file, and names the reduced channels in ``summary.waveforms.reduced``.
``archiver_downsample`` and the gallery's chart data carry the same
``reduction``. A waveform archived whole states no reduction.

Changing any of the three keys changes what the archive holds, so the next
``osprey up`` generates its history again.

.. _va-archive-waveform-cadence:

How often a reduced waveform is archived
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A trace is a document of its own for each channel and instant, so the size of
an archive of images is set by how often a trace is stored. One key of the
``va_archiver:`` block states it for the waveforms stored as block means,
apart from the cadence of everything else:

.. code-block:: yaml

   va_archiver:
     waveform_oversize: downsample
     waveform_reduced_elements: 16000
     waveform_reduced_cadence_sec: 3600     # one reduced trace an hour

``waveform_reduced_cadence_sec`` is the seconds between the archived traces of
a waveform stored as block means, pulsed or held. Left out, it is
``tail_cadence_sec``. A waveform archived whole is not slowed by it: it keeps
one trace every ``tail_cadence_sec``. So the block above reads: a waveform
above the limit is archived as block means of at most 16,000 elements once an
hour, and every other waveform as it was without the two keys. The key must be
a whole multiple of ``tail_cadence_sec``: every trace then sits on an instant
that also holds a sample of each scalar, so a read of a waveform beside a
scalar finds both at the trace's instant. The scalars keep their own two
cadences. Under ``omit`` no waveform is reduced and the key changes nothing.

The generated history and the recorder follow the key alike. Every trace is kept for
``retention_days``; the hot span holds no denser traces, as before. Changing
the key changes what the archive holds, so the next ``osprey up`` generates its
history again.

Where a waveform is stored as block means, ``osprey build`` states what the
archived waveforms cost: the documents of each over the retention window and
their size as the store receives them, before it compresses them. Where the
reduced waveforms have a cadence of their own, the first line counts them,
with that cadence and their size together, and a later line does the same for
the waveforms archived whole; here, an image and a trace of 1,024 elements:

.. code-block:: text

   1 waveform is archived every 3,600 s (va_archiver.waveform_reduced_cadence_sec) over 30 days, 1 above va_archiver.waveform_max_elements: 720 documents a channel, about 148.2 MB
   waveform CAM:image: 720 documents of [104, 139] block means, about 148.2 MB
   1 other waveform is archived whole every 60 s (va_archiver.tail_cadence_sec): 43,200 documents a channel, about 575.7 MB
   2 archived waveforms: about 723.9 MB before the store compresses it

The build warns, and goes on, where the archived waveforms together are above
100 GB before compression. The store compresses an image to between a sixth and
a third, so such an archive is tens of gigabytes on disk or more, which a
volume should be given on purpose. The archive job logs the same lines.

.. warning::

   A reduced image is still a large document. At the default cadence (one a
   minute for 30 days) the archive writes 43,200 documents per channel.
   Forty-six cameras of 1038 x 1390 16-bit pixels reduced to the default limit
   are then about 1.8 TB on disk; reduced to 16,000 elements they are still
   about 130 GB. Before turning ``downsample`` on for images, set
   ``waveform_reduced_cadence_sec``, lower ``waveform_reduced_elements`` or
   shorten ``retention_days``, and give the store's volume the room.

   A waveform archived whole costs a document a minute as well, whatever the
   two keys say: a trace of 131,072 elements is about 2 MB a document as the
   store receives it, 86 GB over the same 30 days. The build's last line counts
   those too. Lower ``waveform_max_elements`` below such a trace to have it
   reduced and slowed with the images.

.. _va-archive-waveform-images:

Images as thumbnails, whatever their size
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The size of a waveform does not say whether it is an image: a camera frame of
300 x 300 pixels has fewer elements than a trace of 131,072 samples, so no
``waveform_max_elements`` reduces the one and keeps the other whole. One more
key tells them apart by their dimensions:

.. code-block:: yaml

   va_archiver:
     waveform_reduce_images: true
     waveform_reduced_elements: 16000       # an image: at most this many block means
     waveform_reduced_cadence_sec: 3600     # and one trace of it an hour

``waveform_reduce_images`` is ``false`` unless the block states it, and a
block without it archives every waveform as the sections above say. Set to
``true``, it changes what happens to an **image**, a waveform whose ``shape``
has two or more axes longer than one:

- an image of more than ``waveform_reduced_elements`` elements is archived as
  block means of at most that many, whatever ``waveform_max_elements`` and
  ``waveform_oversize`` say. It is never left out. Each axis is cut by the
  same factor, as for any reduced waveform, so the stored trace is an image of
  the same number of axes and nearly the same aspect ratio;
- an image of no more elements than that is archived whole;
- either way it is archived every ``waveform_reduced_cadence_sec``
  (``tail_cadence_sec`` where that is left out), so all the images of an
  archive are on one grid.

A waveform with one axis longer than one (``[131072]``, and ``[1, 131072]``
too) is no image, and the key changes nothing of it: whole at
``tail_cadence_sec`` up to ``waveform_max_elements``, and above it what
``waveform_oversize`` says. The key needs ``waveform_reduced_elements``; the
build refuses a block that states the one without the other.

The build names each reduced image and counts, in its first line, how many
waveforms are on the reduced grid as images and how many for being above the
limit; here, two cameras and a trace of 1,024 elements:

.. code-block:: text

   2 waveforms are archived every 3,600 s (va_archiver.waveform_reduced_cadence_sec) over 30 days, 2 as images (va_archiver.waveform_reduce_images): 720 documents a channel, about 248.3 MB
   waveform CAM:image: 720 documents of [104, 139] block means, about 148.2 MB
   waveform CAM:spot: 720 documents of [100, 100] block means, about 100.1 MB
   1 other waveform is archived whole every 60 s (va_archiver.tail_cadence_sec): 43,200 documents a channel, about 575.7 MB
   3 archived waveforms: about 824.0 MB before the store compresses it

The generated history and the recorder follow the key alike, and changing it
generates the history again on the next ``osprey up``.

What the archive will not claim
-------------------------------

Ask for a window older than the archive reaches and you get **no points** —
not a plausible-looking series stretched to fill the request. ``get_metadata``
likewise reports the oldest and newest samples the collection really holds,
rather than the window the profile declared. The archive never claims more than
it has.

The honesty rule
================

There is one configuration this stack refuses: a control target the deployment
stands up for itself and serves over the network, paired with the **mock
archiver**. Such a target is the virtual accelerator served from its
container, or the stand-in. No archiver set at all resolves to the
same thing as the mock archiver, so it is refused the same way.

The reason is what the two do differently. The Virtual Accelerator serves
channels that move for modelled reasons: you step a corrector, the orbit
responds. The mock archiver does not store anything; it synthesizes a
plausible-looking history at read time, for questions nobody recorded the answer
to. Put them together and the agent reports a past that never happened, next to a
present that did. Nothing connects the two, so the fiction can never be caught
by disagreeing with the machine it claims to describe.

The pairing is refused at every point it can be created:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Where
     - What happens
   * - ``osprey build``
     - The build refuses the profile, and names the profile keys to change: add
       a ``va_archiver:`` block (which is what makes the store exist) and set
       ``config: {archiver.type: mongodb_archiver}``, or, for a deployment that
       is meant to keep no history, set ``config: {archiver.type: no_archiver}``.
   * - ``osprey up`` / ``restart``
     - The deploy aborts before starting anything, and names the ``config.yml``
       edit: set ``type:`` under ``archiver:`` to a connector reading a store
       this stack writes, or serve the simulator in process
       (``control_system.connector.virtual_accelerator.serving: in_process``).
   * - MCP server startup
     - The server refuses to start on such a ``config.yml``, so a file
       hand-edited after the build cannot quietly bring the pairing back.
   * - ``osprey validate``
     - Reports the same refusal without building anything, so the pairing is
       caught the moment it is written into ``profile.yml`` rather than at
       deploy time.

Two pairings that look similar are perfectly legal, because nothing lies in
either:

- **The simulator in process + mock archiver** is the honestly storeless
  deployment. It has no recorder, so a synthesized archive is the only one it
  can have, and nothing is claimed to be real.
- **EPICS + mock archiver** is a real machine that simply has no archive
  attached yet.

A served simulator with no archive
----------------------------------

A deployment may also decide to keep no history at all, for example one whose
facility serves so many channels that recording them all is not worth the
store. It says so in its profile, and drops the ``va_archiver:`` block:

.. code-block:: yaml

   config:
     archiver.type: no_archiver

Nothing is invented and nothing is stored, so the build accepts the type beside
a served simulator and beside a stand-in. The build renders no archive
store, no recorder and no archive job. What reads the archive answers that there
is none:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Reader
     - What it does
   * - ``archiver_read``
     - Answers ``no_archive`` on every target, saying that the deployment
       keeps no history. No connector is opened.
   * - The optimizer's knob history
     - Reports the history as not available; the panel draws without it.
   * - Trends on the screens
     - No trend reader is configured, for any target.
   * - The channel directory
     - Lists no archive among its services, and reports each target as having
       no archive.
   * - The ``archiver_freshness`` health probe
     - Skips: a store that is not meant to exist is not a failure.

The type has to be stated. A profile with no ``archiver.type`` still resolves
to the mock archiver, and is still refused beside a served simulator. The build
also refuses ``no_archiver`` together with a ``va_archiver:`` block, which
would deploy a store that nothing reads.

A ``mongodb`` service the profile declares for another database
(``services: {mongodb: {template: osprey.mongodb}}``) is kept: it starts with
the stack, and the deploy neither writes history to it nor renders an archive job for it.

.. warning::

   ``config.yml`` is read as **nested sections**. A top-level dotted line like
   ``archiver.type: mongodb_archiver`` added at the top of the file configures
   nothing at all — the archiver is whatever the ``archiver:`` section says.
   The refusal messages call this out when they find such a line, rather than
   reporting the key as merely unset.
