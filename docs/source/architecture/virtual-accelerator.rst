.. _architecture-virtual-accelerator:

===================
Virtual Accelerator
===================

The Virtual Accelerator is a single container that puts a whole facility on
real EPICS. One process serves the facility's entire channel namespace from the
simulator view ``osprey build`` writes. Behind the channels a facility wires to
a deck sits a physics model built through the `LUME
<https://www.lume.science/>`_ model interface: the shipped pyat engine wraps a
pyAT lattice as a ``LUMEModel`` via ``lume-pyat``, so that writing a corrector
moves the orbit that the BPMs report. The behaviour model serves every channel no
model wires, so a client sees one whole facility rather than a physics island
surrounded by dead addresses. A second shipped engine, ``injection``, needs no
deck: it steps an injection chain through each shot a client requests, so
software that runs injection has an injector to ask (`Time-driven models`_).
Served in process
(``control_system.connector.virtual_accelerator.serving: in_process``), the
same simulator reads the same view through the same composite, with no
container and no network.

This page is about how those pieces fit. Running one, and the
``control_system.type`` switch that selects it, are in
:doc:`/how-to/control-systems/use-virtual-accelerator`.

The layer map
=============

The service lives at ``src/osprey/services/virtual_accelerator/``:

.. raw:: html
   :file: ../_diagrams/va-layer-map.html

``entrypoint.py`` builds one composite over the simulator view and hands it to
``ModelRunner`` in ``serving/``, which serves it on both transports. Under the
composite, each physics model is an engine plug-in reached only through its
``set()`` and ``get()``; that boundary is what makes the physics replaceable
(see `Bringing your own model`_).

What gets served
================

The served list is the simulator view's ``addresses.json``: its ``channels``,
every channel address the facility declares, then one
``<code>:SIM:<model>:STATUS`` address for each simulated model, then the
view's ``server_health`` list: read-only ``<code>:SIM:<model>:HEARTBEAT``,
``UPTIME`` and ``ENGINEER`` addresses for every simulated model, the behaviour
model included. Which models are simulated is the view's ``simulated_models.json``, with
the behaviour model (``texture``) always last. A physics model is one child of the composite,
built from the view's ``variables.json`` and its deck,
``decks/<model>.<its suffix>``, through the engine plug-in its record names;
the behaviour model serves every channel no model wires. The container's ready line
prints how many channels it serves, so the count is read off the running
service rather than kept in prose that would rot.

The entrypoint, the runner and the model surface read the view through
``osprey_connectors.simulation.view.SimulatorView``, the one reader every
consumer of a view opens it with. A wiring record of ``variables.json`` is
one quantity of a device or place, with the channels that set it under
``inputs`` and those that read it under ``reads``. Each record states what its
engine's ``describe()`` said of it at build time, written into the facility
file:

- its ``engine_role``: ``setpoint``, ``readback``, ``monitor`` or ``output``;
- the transverse ``plane`` it steers or reads: ``x``, ``y`` or none;
- its ``refresh``: ``pass``, a value each write's solve updates;
  ``periodic``, one only the periodic solve publishes; ``fast``, one read at
  the fast period, ``simulation.fast_tick_s`` (default ``0.1`` seconds); or
  ``event``, one that changes with each event the engine raises, such as a
  shot.

The reader lists a record's channels one by one, as *bindings*: a record with
a setpoint and a readback gives a binding of direction ``write`` and one of
direction ``read``. A channel entry that states further addresses under
``also`` is still one binding and one engine variable, named by its
``address``. The served composite answers a read, a write or a readout group
under a further address as it answers that address, so every address of an
entry shows one value at one instant; no engine sees a further address.

Each channel also names the node it is ``on``.

The simulator publishes channel values in *passes*: one after each write, one at
start-up, the periodic passes, and the timed passes of a view holding a
``fast`` or ``event`` channel or a waveform posted at a rate. Both venues
follow the same rules, read the same
``simulation.tick_s`` and ``simulation.fast_tick_s``, and differ only in where
the passes go: in a container they post to Channel Access and PVAccess, in
process they tell the connector's subscriptions. A read differs too: in a
container it answers the value the last pass posted, in process it is
computed at its own instant.

- **What a write's pass reads.** It reads what the write can change, and
  never a channel whose binding refreshes ``periodic``; the next periodic pass
  publishes those. A physics setting reads itself, its readback and what its
  model computes from its settings. A setting no model wires reads itself,
  the readback it pairs with and the channels derived from it. A write to any
  other channel reads every served channel.
- **What a write's pass posts.** Of what it reads, it posts the written
  channels and those whose value or undefined condition changed. An unchanged
  channel keeps the timestamp of its last post.
- **What the periodic pass does.** The start-up pass posts every channel. A
  periodic pass reads every channel and posts those whose value or undefined
  condition changed since their last post, and the channels of a write
  refused since, which clears the alarm that write raised. The next
  periodic pass starts one tick (``simulation.tick_s``) after the last one
  ended: the tick is a pause between passes, not a rate.
- **What a timed pass does.** A timed pass runs at the earlier of the next
  fast period and the composite's next deadline, such as a shot's next step.
  It advances the composite and posts the ``event`` channels that fired and,
  when the fast period fell due, the ``fast`` channels. Each raises a Channel
  Access event even at a repeated value, unless a ``frozen`` or
  ``disconnected`` fault holds it. A view with no ``fast`` or ``event``
  channel and no stream runs no timed pass.
- **What a stream is.** A waveform whose behaviour states ``stream`` is posted
  ``rate_hz`` times a second at the value it holds. Its next post is one of
  the composite's deadlines, on a grid of the rate counted from the epoch, so
  the timed pass that falls due there posts it and the channels that count
  it, each with a Channel Access event. A pass that comes late posts once and
  rejoins the grid. While the stream's ``enable`` channel is off the stream
  has no deadline and nothing is posted. The posts are counted in the model:
  the counter channel, the ``uniqueId`` of the array on PVAccess and the
  events a monitor receives are one number, and a reset of the simulation
  returns it to zero. An unchanged frame is the one array the model holds, so
  no pass compares its elements to decide whether to post it. Only the
  virtual accelerator in a container, or in process with ``evolve: true``,
  posts streams.
- **What a frame is.** A stream whose behaviour states ``frame`` shows a picture
  computed for a grid point of its rate: the point of its last post, and
  where nothing posts it the point before the read. The behaviour model computes the
  picture at the first read after the post and holds it until the next post,
  so no pass computes a picture nobody reads and every read of one post is
  one array. It reads the channels the behaviour names as a client would, its own
  directly and another model's through the composite, and a channel that
  reads nothing draws no spot. The noise is drawn with the keyed draws of the
  float channels, keyed by channel, grid instant and pixel. The posts, their
  grid and their numbering are the stream's, unchanged.

**When a put is acknowledged.** A put with callback completes when the
write's own pass has: the model holds the value and the pass has posted. It
does not wait for a periodic pass to finish, however many channels the view
serves. The server does one thing at a time, in the order it was asked, and a
periodic pass stops after every 2000 channels to let whatever arrived
meanwhile go first, so a write, a timed pass or a model RPC call waits for
one such slice at most. On Channel Access the client is told within about
10 ms of the write's pass. A put without callback returns at once and is
served the same way.

Timed passes take their turn with the others, so one waits while a write's
solve runs: the fast period and a shot's step offsets hold between solves,
not through one. A long post holds them back less: a start-up, reset or
write pass posting more than 2000 channels posts them in slices and runs a
due timed pass between two. The ``event`` channels one advance fired go
together in the first slice, however many, so no timed pass posts a later
step between two of them.

A view an older OSPREY wrote is refused before the ready line, with a message
asking for ``osprey build``. The current schema is
``osprey.facility.simulator/6``.

Two transports, one write path
==============================

One process serves both protocols. **Channel Access carries the whole
namespace and is the authoritative view**; PVAccess additionally serves the
model's own variables natively. Every setpoint write from either transport
passes the same value-range check and physics hand-off, and is committed on both views — a write on either transport moves
both, a refused write moves neither. Only the completion differs, forced by
the protocols: CA put-completion carries no status, so a refusal withholds the
echo and raises an alarm; a PVAccess put completes with the model's error
string. A write outside the setpoint's value range is refused this way, as
in process. The ``virtual_accelerator`` instance publishes two ports from its
container: Channel Access (``5064/tcp``) and pvAccess (``5075/tcp`` unless
``virtual_accelerator.pva_port`` names another), the second of them for the
model surface described below. A pvAccess client reaches that port by name
server (``EPICS_PVA_NAME_SERVERS=<host>:<port>``),
which is TCP, so TCP is all that is published — there is no UDP search to
answer. A stand-in instance publishes its Channel Access port alone: the model
surface belongs to the ``virtual_accelerator`` instance.

A process can serve Channel Access alone. ``VA_TRANSPORTS=ca`` in its
environment creates no PVAccess server: the process opens no PVAccess socket,
TCP or UDP, which matters where it must listen on one interface only, because
the PVAccess server's search socket is bound to every interface. Channel
Access still carries the whole namespace, and the health record is kept as
before. What goes with PVAccess is the model surface: the model RPC is not
served, so model-only variables cannot be reached. The default, ``ca,pva``,
serves both; any other value refuses the boot.

Physics is optional
===================

Which models are served is the view's ``simulated_models.json``, written from the
profile's ``simulation.models``; the behaviour model is always served, last. A
render whose served set is ``texture`` alone boots the same service with no
physics model built. It serves the same channels, without the status address a
physics model adds: a setpoint latches its written value and a readback
follows its behaviour. That is what makes the service usable for a facility that has
a channel list but no model behind it yet.

Time-driven models
==================

A lattice model changes only when it is solved. An injector does not wait for
a solve: a shot plays out over a fraction of a second, and the software
watching it expects each reading to step on time. A model whose engine states
the time contract (see :ref:`extending-lume-model`) is therefore
*time-driven*: a state machine with no thread or clock of its own, which the
composite advances.

Served, the composite advances each time-driven model at its build, rebuild
and reset and before every read and write, and hands it the client writes
that reach it. Only a client write starts what a write triggers; a restore, a
scenario's start state and a write a ``stuck`` or ``disconnected`` setpoint
holds start nothing. A rebuild, which every apply and reset makes, discards
what a model had pending. In process nothing advances the model: it serves its
start values and a write starts nothing. A connector that states
``evolve: true`` is the exception: its composite is built to evolve, advances
on every read and write, and runs the timed passes as the container does.
The container always advances its models, which is what it is for, so the
build refuses ``evolve`` on a deployment whose ``va`` runs there.
Connectors share the setpoints written and nothing a model reached in time,
so that state is the one connector's, and a connector taking up another's
writes restores them without a client write: a request among them starts
nothing (:ref:`Shots in process <va-in-process-evolve>`).

The shipped ``injection`` engine (``osprey.simulation.engines.injection``) is
time-driven. A model naming it names no deck: its wiring
records and settings are the whole chain. A client write of its request
starts a shot, which steps each reading at its own offset; those readings and
the free-running cycle signal refresh ``event``, the fast copy of the stored
current refreshes ``fast``, and the setpoints and the stored current refresh
``pass``. It is the only source of shots. Declaring a chain is in
:ref:`va-injection-chain`.

The shipped ``ladder`` engine (``osprey.simulation.engines.ladder``) is the
third, and deckless too. It holds a discrete device state: a client write of
one of its commands takes the device to that command's rung, and its state
bits, which refresh ``event``, show the rung. Nothing in it happens with
time, so it has no deadline; it states the time contract because a press is
a client write. It reads the channels that refuse its commands as model
inputs. Declaring one is in :ref:`va-state-ladder`.

A ``pyat`` ring whose settings state a ``turn_by_turn`` block is time-driven
too. It reads a chain's shot counter, charge and stored current as model
inputs; a rise of the counter outside a baseline is a shot, which the next
advance tracks through the deck for the monitors a client write armed. A
model that wires the charge at an element tracks every shot, armed or not. The
arrays and the shot's read-outs (the turns tracked, the turns survived, the
monitors reached and the shot's status) are emitted in one advance and
``armed`` drops in a later one, where the monitor's count of its records rises
too, so a client sees the arrays before ``armed`` reads ``0``; a client checks
the alarm as well, which is what tells a failed model. Where a wired
``delivery_delay`` is above 0, ``armed`` drops with the shot, the arrays follow at
their time, a deadline of the model, and the count after them. A shot that
cannot be tracked completes the same handshake: its status says whether the bunch could not be set up or an unexpected error was
raised, and the cause is logged. Its
outputs refresh ``event`` and its settings ``pass``. Tracking runs inside the
advance and holds the serving loop for its length, a read answering from the
last post meanwhile. Wiring a ring is in :ref:`va-turn-by-turn`.

A periodic ring without a closed orbit, as with its RF off or in the middle
of a load whose settings are stable only together, keeps serving: every write
lands, the readings that have no value read NaN with the ``udf`` condition,
and the model's status channel carries the solve's reason until a write
brings the closed orbit back. A turn-by-turn ring is built to serve in that
state, so its status stays ``ok`` and only the readings carry the condition.

Model inputs
============

A model may read records another model wires: its *inputs*, declared on the
model record (see :ref:`architecture-simulation-models`). An input is a value
handed over, not a shared channel: the producer serves the address, and the
consumer's engine receives the producer's plain value through
``take_inputs``.

- **Order.** The composite orders its models so every producer comes before
  its consumers, the rest in name order. A facility without inputs keeps name
  order and makes no delivery.
- **Delivery.** Served, a consumer gets its inputs immediately before each
  advance of it, so it sees what its producers reached on that same pass. A
  client write to a producer reaches its consumers on the next pass; there is
  no separate delivery after a write.
- **Baseline.** A delivery is a *baseline* when it is the first after the
  consumer or one of its producers was built, rebuilt or reset; a scenario
  change rebuilds every model, so it is one too. A baseline says "start from
  here": the engine compares nothing against what it held, so a step in an
  input across a rebuild triggers nothing.
- **A failed producer.** Its inputs are left out of the delivery; when none
  remain, no call is made. A ``take_inputs`` that raises fails the consumer.

The served Virtual Accelerator advances time. In process the composite does
not evolve unless the connector states ``evolve: true``: it delivers at
build, at reset and after every write, each delivery a baseline, so an input
never starts anything there.

The LUME stack and its pins
===========================

Three young upstream packages are pinned exactly, because their surfaces are
still settling:

.. list-table::
   :header-rows: 1
   :widths: 30 18 52

   * - Package
     - Pin
     - What it contributes
   * - ``lume-base``
     - ``0.5.0``
     - The generic model contract: ``LUMEModel``, ``ScalarVariable``.
   * - ``lume-pyat``
     - ``0.2.0``
     - The facility-agnostic pyAT backend --- one persistent lattice, atomic
       multi-variable writes, one solve per batch, rollback on a lost closed
       orbit.
   * - ``lume-pva-apg[ca,pva]``
     - ``0.2.2``
     - The serving stack ``runner.py`` subclasses --- ``pcaspy`` for Channel
       Access, ``p4p`` for PVAccess.

       Releases 0.1.3 to 0.2.2 add the features OSPREY relies on, listed
       below the table.

OSPREY relies on these ``lume-pva-apg`` features, by the release that added
them:

- **0.1.3** adds the two hooks the model surface is built on:
  ``_enqueue(..., jobs=)``, which runs a callable on the run loop's own thread
  batched with the writes already queued there, and ``_cycle_output_names()``,
  which lets a subclass narrow the set of variables re-read after each cycle.
- **0.1.4** makes the model info the server announces follow the
  configuration it was given, so a variable held back from the channel
  namespace is not advertised as one.
- **0.1.5** takes each variable's display precision and description from the
  runner configuration, raises an alarm on an output the model names as
  failed, serves integer variables as integers on PVAccess, and exposes a
  public tick period whose ticks coalesce.
- **0.1.6** adds the forced-event hook, through which a repeated value on a
  ``fast`` or ``event`` channel reaches a Channel Access monitor; lets the
  runner narrow a pass's rollback snapshot; and raises the Channel Access
  events of a post at the cost of the channels posted, not of every channel
  served.
- **0.1.7** creates the PVAccess server only when the configuration serves
  PVAccess, which is what lets a process serve Channel Access alone.
- **0.2.0** serves an array of an integer type on Channel Access in the
  narrowest type that holds it --- ``uint8`` and ``int8`` as ``CHAR``,
  ``int16`` as ``SHORT``, ``uint16`` and ``int32`` as ``LONG``, ``uint32`` as
  ``DOUBLE`` --- and writes the dimensions of an NTNDArray in the standard
  order, so a client reads an array of rows and columns back in that shape.
- **0.2.1** hands an array to Channel Access as one typed buffer in the
  channel's wire type rather than as a list of numbers, so a served image
  costs about its own size in memory, not several times it.
- **0.2.2** shares one PVAccess type object between all variables of the
  same structure rather than building one per variable, which saves about
  9 KB of memory per served channel. Nothing on the wire changes.

``pcaspy`` publishes wheels for linux-x86_64 only, so the ``lume-pva-apg``
entry that brings it is marked accordingly, and ``serving/runner.py`` alone is
unimportable off that platform; it is reached lazily, and the rest of ``serving/`` imports anywhere.
The live Channel Access suites run in the container venue under
``scripts/va/live_ca/``.

What OSPREY ships on top of ``lume-pyat`` is the *facility adapter*, not the
pyAT machinery: the pyat engine plug-in (``osprey.simulation.engines.pyat``,
with ``variable_from_wiring`` in ``pyat_variables``) supplies only the facts
upstream cannot know — which deck to build, how a hardware value becomes a
strength through its record's calibration, which variables exist, and how a
failed build reads on the model's ``STATUS`` channel.

Bringing your own model
=======================

The runner serves one composite, and the composite builds one child per
simulated model from the view's ``variables.json`` and the model's deck,
``decks/<model>.<its suffix>``, through the engine plug-in the model's record names:
its ``engine``, looked up in the ``osprey_connectors.simulation.engines``
entry-point group. Nothing in the entrypoint, a profile or ``.env`` names an engine.

**A pyAT deck is data.** Any facility's pyAT deck is served by the shipped
``pyat`` engine. The facility tree stages it beside the model record that names
it and the wiring that ties channels to its elements, and ``osprey build``
copies it byte for byte into the view. How a tree comes to carry one is in
:doc:`/how-to/control-systems/use-virtual-accelerator`.

**Any other backend is a plug-in.** A surrogate, Cheetah or Bmad is a different
``LUMEModel``, so it arrives as an engine module registered under that group,
whose ``build(model, wiring, deck, settings, active=...)`` returns it. The
facility declares the package that carries it in ``simulation/engines.yaml``
(:ref:`machine-repository-engine-packages`), and ``osprey build`` installs it
into the virtual accelerator's image; the entrypoint stays the shipped one.

Either way the serving layer does not change. Each variable is named for a
channel address its wiring record lists before the engine sees it, so a
backend parses no channel names. The extension seam is under
:ref:`extending-lume-model`.

Served and model-only variables
-------------------------------

A model declares more variables than the facility serves as channels. The line
between the two is drawn by name alone: a variable is **served** when its name
is an address of ``addresses.json``, and **model-only** when it is not. Served
variables are read and written like any other channel, on either transport.
Model-only variables sit on no channel at all; the model RPC is the only way to
reach them, as ``<model>/<name>``.

Where the line falls here is not a judgement call. The pyat engine names every
variable it builds from a wiring record for a channel address that record
lists, so the served half is exactly the model's wired addresses. Everything
on the model-only half is something the model declares beside them: the errors
every wired monitor and magnet can carry, and the optics of the whole solved
lattice.

That RPC is one pvAccess channel, ``model_rpc``, and it takes six verbs.
``info`` lists every served address with ``surface: served``, then each built
model's own variables as ``<model>/<name>`` with ``surface: model``, each with
its name, unit, value range and whether it is read-only. ``get`` reads served
addresses from the composite and model variables from their model. ``diff``
puts the value the control system serves beside the composite's own for every
channel of ``addresses.json``, the composite's read without motion or readout.
``status`` reports on the server itself: ``instance``, ``endpoint``,
``last_cycle_ms``, ``queue_depth``, ``uptime_s``, ``last_refused_write``,
``last_failed_pass``, which is ``null`` or the ``error`` and ``uptime_s`` of
the latest publishing pass that failed, and ``health``, the server's health
record.
``set`` writes model variables only: a served address, a value that is not
finite and a name the composite refuses are each refused. ``reset`` writes
every drifted writable model variable back to the value it held when its model
was built at the active scenarios, and returns the names it reset.

The health record counts every publishing pass. Its ``state`` is ``serving``
when the latest pass succeeded, ``degraded`` while up to
``failed_pass_tolerance`` passes in a row have failed (three by default), and
``failed`` once more than that have; a pass that succeeds returns it to
``serving``. It also carries the latest pass's outcome, ``uptime_s`` and
wall-clock ``at``, the ``passes_ok`` and ``passes_failed`` counters, and the
latest failed pass. The runner rewrites the record atomically to
``/run/osprey-va/health.json`` inside the container after every pass, and the
container's compose healthcheck reads that file: it passes while the record is
``serving`` or ``degraded`` and fails on ``failed``, a missing file or one that
is not JSON. The ready line the container prints at boot reports the first
pass only.

Those two write verbs ask for an administrative token. The container reads it
from ``VA_MODEL_WRITE_TOKEN`` at startup and compares what a caller presents
against it; a call carrying no token, or a token that does not match, is
refused before any model is touched, and a container started without the
variable set refuses model writes outright. The read verbs are not gated.

The model-only roster is the wiring's own. A readout or supply error is named
``<address>/<field>`` after the wired address it perturbs, so no error name is
a channel address. A monitor reading carries ``offset``, ``gain``, ``noise``
and ``polarity`` on its own axis. A monitor carries one ``roll``, named
``<element>/roll`` after its element, since a roll turns both planes at once;
a scenario states it on the monitor's device. A setpoint on ``PolynomB`` or ``KickAngle`` carries
``cal_factor``, ``cal_offset`` and ``polarity``; all three are the supply's, so
where one element is driven by two setpoints, each is miscalibrated alone. The
supply delivers ``(setpoint * cal_factor + cal_offset) * polarity`` from the
moment the error is written, on the value the setpoint already holds. A
``polarity`` of -1 is a supply wired the wrong way, and ``cal_factor`` states
no sign. A cavity
setpoint carries the one field that names a real error of it: ``cal_offset``
on ``Frequency`` and on ``TimeLag``, ``cal_factor`` on ``Voltage``
(:ref:`va-rf-setpoints`). A monitor's
roll turns the beam position in the deck's unit, before the monitor's
conversion to the unit it publishes, and its offset, gain, noise and polarity
then act on the published reading: the offset is subtracted, the polarity
applied, the noise added and the gain multiplied in, in that order.

A monitor's errors are the monitor's, not one record's. On a turn-by-turn
ring (:ref:`va-turn-by-turn`) the errors stated on a monitor's orbit reading
act on its ``turn_x`` and ``turn_y`` arrays through the same chain in the
same order, sample by sample, so an offset stated once shifts the orbit
reading and every turn alike. The ``offset`` and ``noise`` values stay in the
unit the orbit reading publishes; the arrays show them in metres. The
monitor's ``turn_sum`` record carries one error of its own, ``gain``: the
factor on the beam sum that monitor reads, so monitors read one charge
differently. It acts on the sum array alone, before the sum's noise and
floor, and the position errors never reach the sum. Where the ring's settings
state a button pickup for the monitor, the same record also carries one gain
per button, ``button_1`` to ``button_<N>``: the factor on that button's
signal, before the sum and the positions are formed from the buttons, so
uneven buttons show as a position offset. The position errors then act on
what the buttons read.

Four read-only arrays sit beside them: ``tunes``, ``chromaticity``,
``beta_at_monitors`` and ``orbit_at_monitors``, the last two one row per
monitor element in lattice order. A ``single_pass`` model has no tunes, so it
declares neither of the first two. They are computed when one of them is read
and served from memory until the next solve, so a setpoint write never pays
for them.

The imperfections a model starts from are scenario errors. A scenario under
``facility/simulation/scenarios/`` states them in its ``errors`` block, where
each sits: on a channel, a device, an element under a place, or a place
(:ref:`scenario-errors`). The build resolves each to its model and the target
the model keys it by, and the composite writes them into its models when the
scenario is active. Channel
faults, named in the scenario's ``channel_faults`` block, are faults of the
composite's channel layer rather than of a model, and act on channels a model wires and
those the behaviour model answers alike. A ``stuck`` setpoint accepts a write, reads the value
written, and forwards none of it; its readback shows the model where it
was. A ``frozen`` reading serves the value it served when the scenario became
active. A ``disconnected`` channel holds writes as ``stuck`` does, and its
reading serves not-a-number, or for a non-float the value it served when the
scenario became active, with the ``udf`` condition. An ``unreachable`` channel
gives no answer at all, as if its server were down, while every other channel
keeps answering.

Element errors are the magnets' own imperfections. One series supply address
feeds many magnets, so these are keyed by the served deck element's name
rather than by an address: ``<element>/dx``, ``<element>/dy`` and
``<element>/roll`` on every element a setpoint or a non-monitor readback is wired to,
and ``<element>/dB<n>`` and ``<element>/dA<n>`` (``n`` from 0 to 9, the index
into ``PolynomB`` or ``PolynomA``) on every element bound on a polynomial. A
scenario states them on the magnet's device, ``errors.devices`` as
``{SR/QF_01: {dx: 1.0e-4, dB2: 0.3}}``, which reaches every element of the
device, or on one element, ``errors.elements`` as
``{SR: {QF_01_1: {dx: 1.0e-4}}}``.
Each takes an explicit value; ``dx`` and ``dy`` are bounded to 2 cm and
``roll`` to 0.1 rad, and a multipole delta must be finite. The bound on ``dx``
and ``dy`` guards against a value typed in the wrong unit. It is the same for
every element and says nothing about the element's aperture. The engine draws
nothing at random: a random realisation of errors is the scenario author's to
draw and write down, so the same scenario always boots the same model.

A magnet no wiring record names by ``element`` carries none of these on its
own: a bend whose only channel is wired to the deck's ``energy``, say, or a
magnet with no channel at all. The model's ``pyat`` settings declare such an
element under ``error_elements``:

.. code-block:: yaml

   settings:
     pyat:
       solve: periodic
       error_elements:
       - element: BEND_1_1
         multipoles: true
       - element: SEPTUM

A declared element carries ``dx``, ``dy`` and ``roll``, and with ``multipoles:
true`` also ``dB<n>`` and ``dA<n>``, with the bounds of an element the
wiring names. ``multipoles`` is false when left out, and may be true only on an
element that has both ``PolynomB`` and ``PolynomA``. Declaring an element the
wiring already names is allowed and can only add slots: it carries the union of
the two. The build stops, naming the element, when a declared element is not in
the deck or is in it more than once, and when the list names an element twice.
A monitor's element takes readout errors instead, so declaring one is refused,
with the same words by the scenario check of ``osprey build`` and when the
model is built.

The errors are applied once, when the model is built. A misalignment becomes
the element's entrance and exit transforms. A multipole delta is added to its
coefficient and held there: a setpoint write on the same coefficient moves the
nominal strength and keeps the delta, and the setpoint reads back what was
written. Systematic multipoles are facts of the deck, written into the lattice
file, not scenario errors. A scenario whose errors leave no closed orbit does
not boot quietly wrong: its model fails with the solve error, which names the
elements that carry an error, and the model's status names the scenario.

An aperture that a ``turn_by_turn`` block states for an element moves with the
element. A drift shifted this way does not steer the beam: it is an obstacle that
takes part of a shot. The mean position behind it still moves, because one side of
the beam is missing. Once the wall reaches the axis, the model has no periodic
optics to match the bunch to, so the block has to state all of ``twiss``:
``beta``, ``alpha`` and ``dispersion``.

One error is the lattice's own: ``lattice/circumference_error``, the length
by which the ring as built differs from its design, in metres and bounded to
10 cm. A scenario states it on the place that holds the ring, as
``errors.places`` ``{SR: {circumference_error: 2.0e-4}}``. It is applied once, when the
model is built, by scaling every drift of the model's copy of the deck by one
factor; the magnets keep their lengths. The beam still makes its harmonic
number of RF periods per turn, so a ring longer by ``dC`` is the design ring
driven at a frequency higher by ``f * dC / C``: the closed orbit moves to the
energy whose path has the design length, and the RF frequency that centres
the beam is lower than the design one by that much. A ``single_pass`` model
declares no such error.

Radiation is not an error but a statement about the deck: ``pyat.radiation:
true`` in a model's settings gives the magnets of the model's copy their
radiating pass methods before any error is applied, for the build and for the
response matrix alike (:ref:`va-radiation`).

A readout error never moves the orbit; it changes what a monitor reports.
``diff`` is where it becomes visible, as a served reading that has parted from
the composite's own value.

.. seealso::

   :doc:`/how-to/control-systems/use-virtual-accelerator`
      Running the Virtual Accelerator, and the ``control_system.type`` switch.

   :doc:`/contributing/extending-osprey`
      The extension seams, including the LUME model seam.

   :doc:`/how-to/control-systems/use-connectors`
      How the EPICS connector reaches a control system, virtual or real.
