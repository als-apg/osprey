.. _reference-scenario-files:

==============
Scenario files
==============

A scenario file is one YAML file under ``facility/simulation/scenarios/``; the file
name is the scenario name. This page lists what the file may hold. Applying
and writing scenarios is in :ref:`how-to-run-scenarios`.

Keys
====

Every key is optional.

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Key
     - Meaning
   * - ``description``
     - What the scenario shows. ``osprey sim list`` prints it.
   * - ``overrides``
     - ``{<address>: <value>}``, the value each channel reads live while the
       scenario is active. On an injection chain's setpoint it is the value
       the chain starts at, and an override of the request starts no shot.
   * - ``errors``
     - What is physically wrong in the simulated machine, by where it sits:
       ``channels``, ``devices``, ``elements`` and ``places``. `Errors`_ says
       what each block takes.
   * - ``channel_faults``
     - Faults of the channel itself, keyed by the fault word (``stuck``,
       ``frozen``, ``disconnected``, ``unreachable``), each listing addresses
       and selections. `Channel faults`_ says what each does.
   * - ``archiver``
     - ``[{channel, events}]``, the history each channel's archive shows.
       `Archive events`_ describes the events.
   * - ``logbook``
     - The entries the scenario narrates, each with ``entry_id``, ``when``
       (``{days_ago, time}``), ``author``, ``title`` and ``text``, and
       optionally ``tags``, ``categories``, ``loto_tag``, ``extra`` and
       ``attachments``. ``attachments`` lists the entry's pictures, each
       ``{path: <picture file>}`` or ``{plot: <plot spec .json>}``, relative
       to the folder ``facility/simulation/scenarios/<name>/``.
   * - ``requests``
     - Requests and notices people filed before the scenario was applied,
       ``[{kind, title, text, sender, when}]``, and optionally ``facts``,
       ``origin``, ``thread`` and ``outcome``. ``kind`` is ``publish``,
       ``access``, ``machine_data``, ``environment``, ``problem``, ``agent``
       or ``notice``, and ``sender`` is a login. A ``thread`` item is
       ``{author, when, text}``. ``outcome`` is ``{state, by}`` with an
       optional ``when`` and ``reason``; ``state`` is ``accepted``, ``live``,
       ``declined`` (which states a ``reason``) or ``withdrawn``, and a
       ``notice`` can only be ``withdrawn``. Every ``when`` is
       ``{days_ago, time}`` and none lies before the request's own.
   * - ``drivers``, ``couple``
     - Slow shared signals, and the channels that follow them.
   * - ``noise``
     - Per-channel noise while the scenario is active, replacing the noise
       the channel's record in ``simulation/behaviours.yaml`` states.
       Write ``{<address>: {absolute: <sigma>}}`` for a sigma in the
       channel's unit. Write ``{<address>: {relative: <fraction>}}`` for a
       sigma that is a fraction of the reading.
   * - ``still``
     - ``all``, or a list of addresses and selections (see
       `Select channels`_). While the scenario is active, those
       readings serve without drift, couplings or noise; readout errors
       still apply.
   * - ``clock``
     - ``wall`` (the default) or ``passes``. On ``passes`` the motion of the
       readings and the time stamps of the posts follow a counted step
       instead of the wall clock, from zero at every change of the active
       scenarios. The step advances once per periodic pass unless
       ``writes_per_step`` is stated.
   * - ``writes_per_step``
     - A whole number of one or more, stated beside ``clock: passes``: one
       step is that many client writes that reached the server's run loop
       since the count last started at zero. A write the model refuses
       counts; a write the server refuses before it queues it (a read-only
       or unknown name, a malformed value) does not. Where several active
       scenarios state it, the smallest number serves. A step change reads
       every served name, so choose a number that makes it rare against the
       client's write rate.
   * - ``start``
     - ``true`` puts the scenario in the start set of every simulator
       instance the deployment runs: the set an instance that has never
       been given one starts in.
   * - ``start_on``
     - The simulator instances whose start set holds the scenario, a list of
       ``va`` and ``standin``: ``start_on: [standin]`` starts it on the live
       stand-in alone. A scenario states ``start`` or ``start_on``, not both.
       An instance the deployment does not run is no error.
   * - ``sessions``
     - Past agent sessions, ``[{slug, title, when, parts}]``. Each part has
       a ``title`` and ``turns``; a ``/clear`` starts the next part. A turn
       has ``prompt`` and ``steps`` (``{tool: {server, name}, input, result,
       approved?}`` or ``{answer}``), and optionally ``at_offset_s``,
       ``channels``, ``logbook_ids`` and ``artifacts``. ``channels`` must be
       facility channels, and ``logbook_ids`` entries of ``nominal`` or the
       scenario itself, or the build stops. The scenario must also state the
       events its sessions tell of, under ``archiver`` and ``logbook``. A
       resumed session that reads the archive then sees the same story. The
       first deploy and every ``osprey sim apply`` on ``va`` lay down the
       sessions of the active set, in place of those an earlier set laid
       down; sessions the operators started are kept.

.. _scenario-errors:

Errors
======

An error is stated where it physically sits, so a scenario reads like the
machine and names no model. The build finds the model that simulates each
error and stops on one it cannot place, naming the fix.

.. code-block:: yaml

   errors:
     channels:                      # an error of one channel's readout or supply
       SR:DIAG:BPM:17:POSITION:X: {polarity: -1}
       SR:MAG:HCM:01:CURRENT:SP: {cal_factor: 0.5}
     devices:                       # every lattice element of the device
       BR/QD01: {dx: 5.0e-5}
       SR/BPM17: {roll: 0.002}
     elements:                      # one element, by name, under a place
       BR: {QD3: {dy: 3.0e-5}}
     places:                        # an error of the whole lattice at a place
       SR: {circumference_error: 1.0e-4}

Every error is a map of fields to values. A bare value is refused: a start
value is an override, so state it under ``overrides``.

- ``channels``: a readout error on a reading (``offset``, ``gain``, ``noise``,
  ``polarity``) or a supply error on a setpoint (``cal_factor``, ``cal_offset``,
  ``polarity``). A setpoint's supply error and its element's misalignment are
  different errors and can both be stated.
- ``devices``: a misalignment (``dx``, ``dy``, ``roll``) or a field error
  (``dB<n>``, ``dA<n>``) of the device's element, or of each of its elements.
  A monitor takes ``roll`` alone, since its offset is a readout error; one
  read only turn by turn takes no roll either.
- ``elements``: the same errors on one lattice element, such as one of a
  device's several elements. The place says which lattice the name is in. A
  monitor's ``roll`` is not stated here; it goes on the monitor's device.
- ``places``: an error of a whole lattice, such as ``circumference_error``,
  under a place that holds every channel the lattice's model wires.

The fields a model takes are its engine's. The build stops on a field the
element or channel does not take, and lists the ones it does.

An error on a model the deployment does not simulate is accepted and has no
effect; one that names nothing on the facility stops the build. ``osprey sim
apply``, ``sim status`` and ``sim list`` name such errors of the active
scenarios by count and model, listing up to three by where they are stated:

.. code-block:: text

   (line-gone: errors at 1 location have no effect (model LTB not simulated): devices.LTB/Q1)

Such an error still conflicts as any other does.

A scenario reaches each channel or element once: a device error and an error
on one of the device's elements stop the build.

Two scenarios of one active set conflict when they state the same field on
the same channel or element: both set ``offset`` on one reading, or a device
error and an error on one of its elements both set ``dx``. Different fields
compose, and both are applied: one scenario's ``polarity`` and another's
``gain`` or ``offset`` on one reading, or a ``polarity`` and a ``cal_factor``
on one setpoint. A monitor's readout error and its roll do not conflict.

An override and an error on the same channel compose too: the override sets
the value, and the error acts on what the supply or the readout does with it.
A ``noise`` or a ``couple`` on a reading composes with a readout error on it
as well: the motion is added to the reading, and the readout error acts on the
moved reading. The ``noise`` block and the error field ``noise`` are two
quantities. A channel fault holds its channel whole, so a set with a channel
fault and an error on that channel is refused.

Select channels
===============

``still`` and ``channel_faults`` name channels by address or by selection. A
selection picks channels by where they sit, so a scenario need not know which
model simulates them; the build resolves it to plain addresses:

.. code-block:: yaml

   still:
     - {place: <place>, engine_role: monitor}
     - {group: <group>, signal: <signal>}
     - <address>

- ``place``: channels on that place or on a place under it.
- ``group``: channels on a device of that group.
- ``signal``: channels stating that ``signal``.
- ``engine_role``: channels whose wiring record has that engine role
  (``setpoint``, ``readback``, ``monitor`` or ``output``).
- ``plane``: channels whose wiring record has that plane.

A channel must match every key of a selection. The build stops on a
selection that names neither a place nor a group, and on one that names a
model. Under ``still`` it also stops on a selection that matches no float
channel, and a matched channel that is not a float is left out.

Archive events
==============

Each entry under ``archiver`` names a channel and its ``events``. Each event
has a shape and one position.

The ``shape`` is one of these:

- ``step``, with ``to``.
- ``ramp``, with ``to``.
- ``spike``, with ``amplitude`` and ``width``, a Gaussian sigma in seconds,
  or a window fraction for a spike placed by ``at``.
- ``burst``, with ``amplitude``, reached at the event and then decaying
  exponentially over ``decay_s``. An optional slower tail ``tail_decay_s``
  carries ``tail_share`` of it.
- ``loss``, with ``amount``, dropped at the event. Only the channel's top-off
  refills it.

The position is one of these:

- ``at``: a fraction from 0 to 1 of the time window read, the same relative
  place in every window. A ramp ends at ``until``, also a fraction.
- ``at_offset``: seconds from the apply-time anchor. A ramp ends at
  ``until_offset``.
- ``at_time``: a daily ``HH:MM:SS`` in the facility time zone.
- ``at_when``: ``{days_ago, time}``. It places the event at the instant a
  logbook entry's ``when`` names.

``at_time`` and ``at_when`` take every shape but ``ramp``.

A ``step`` on a float channel may end with ``until``, ``until_offset`` or
``until_when``. The end must match the step's position and come later than it.
After the end, the channel returns to its baseline. A daily ``at_time`` step
does not end.

.. _scenario-channel-faults:

Channel faults
==============

A channel fault breaks the channel, not the machine behind it. Each fault word
lists the channels it breaks, as addresses and selections (`Select channels`_):

.. code-block:: yaml

   channel_faults:
     unreachable:
       - {place: BTS, signal: current_setpoint}
     stuck:
       - SR:MAG:HCM:01:CURRENT:SP

.. list-table::
   :header-rows: 1
   :widths: 14 14 18 18 22 14

   * - Fault
     - Names
     - Setpoint read
     - Setpoint write
     - Readback or reading read
     - Severity
   * - ``stuck``
     - a setpoint
     - the value last written, its start value before any write
     - accepted, held, forwarded to nothing
     - wired: the model where it was; otherwise its held value, with no echo
     - none
   * - ``frozen``
     - a reading (a readback or a ``none`` channel)
     - n/a
     - n/a
     - the value served when the fault became active; no motion, no model
       update
     - none
   * - ``disconnected``
     - any channel
     - the value last written
     - accepted, held, forwarded to nothing
     - float: not-a-number; any other type: the value served when the fault
       became active
     - ``udf`` on the disconnected reading
   * - ``unreachable``
     - any channel
     - no answer
     - no answer
     - no answer
     - n/a

A disconnected setpoint's readback is the disconnected reading. A setpoint
that is its own readback reads its demand and reports ``udf`` itself.

An unreachable channel behaves like one whose server is down, and answers with
its current value once the fault is cleared. Every other channel keeps
answering: a scenario can silence a line's magnet currents, not its statuses.

A channel fault works on any simulated channel, wired to a model or not, and
holds in both venues of the simulator (:ref:`va-two-venues`). The build stops,
naming the fix, on an empty list, a word that holds no list, a selection that
matches no channel, a channel of a role its word does not fault, a channel two
words reach (through its own address or another address of its wiring record),
the form ``{<address>: <word>}`` and ``stopped_servers``.

A fault on a channel of a model the deployment does not simulate is accepted
and has no effect. ``osprey sim apply``, ``sim status`` and ``sim list`` name
such faults of the active scenarios by word and count, and the model; three
or fewer are listed by address:

.. code-block:: text

   (line-gone: 2 unreachable channel faults have no effect (model LTB not simulated): LTB:Q1:SP, LTB:Q2:SP)

Such a fault still holds its channel whole when sets are checked for conflicts.

On an injection chain (:ref:`va-injection-chain`) a ``stuck`` or
``disconnected`` request starts no shot, and a ``frozen`` reading raises no
monitor event while the fault is active. Applying a scenario mid-shot
abandons the shot: the chain restarts at the new scenario's start state.

.. _reference-scenario-vocabulary:

Vocabulary
==========

The words of the scenario feature, one meaning each. The middle column is the
name the next version of the scenario engine (``v2`` of ``osprey-connectors``,
with the scenario file keys and the ``osprey sim`` command) uses; the right
column is what the current version calls the same thing. Until that version,
the keys and names on this page and in :ref:`how-to-run-scenarios` are the
current ones.

.. list-table::
   :header-rows: 1
   :widths: 18 46 36

   * - Term
     - Meaning
     - Current names
   * - scenario
     - A named set of changes to the simulated machine, one file.
     - scenario
   * - model
     - One simulated machine. A variable belongs to its model alone: two
       models may each hold a variable of one name.
     - model, served model, physics model
   * - errors
     - What is wrong inside a machine, stated where it sits: a misalignment, a
       field error, a wrong polarity.
     - ``errors``, error target, error seed, engine variable
   * - channel fault
     - A channel that is stuck, frozen, disconnected or unreachable. The only
       meaning of "fault".
     - ``channel_faults``
   * - active set
     - The scenarios switched on in one simulator.
     - active set, active scenarios, scenario set, scenario state
   * - start set
     - The set a simulator starts with when none was ever applied to it.
     - start set, ``simulation.default_scenarios``, default set, start marks
   * - base machine
     - The simulated machine with no scenario active.
     - the scenario ``nominal``, baseline scenario, clean model
   * - conflict
     - Two scenarios of one active set change the same thing: the value or
       the behaviour of one channel, or one error field of one channel or
       element of one model. Such a set is refused. A conflict names the
       channel, or the channel or element and the field.
     - overlap, collision, "does not compose", "touch", ``Overlap``
   * - target
     - The control target only, the machine a session talks to: ``live``,
       ``va``, ``standin``. A simulator is called by its control target.
     - control target; also "simulator target", instance,
       ``virtual_accelerator`` / ``live_standin``; also what a scenario writes
   * - apply time
     - The instant an active set was applied; stored history is placed
       against it.
     - anchor, T0, activation anchor, ``--now``
