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
   * - ``faults``
     - ``{<model>: {<address or engine variable>: <value>}}``, faults written
       into a physics model. A value is a scalar or a map
       ``{<fault field>: <value>}`` such as ``{polarity: -1}``.
   * - ``channel_faults``
     - ``{<address>: stuck | frozen | disconnected}``, faults of the channel
       itself. They work on any simulated channel, wired to a model or not.
       `Channel faults`_ says what each does.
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
   * - ``drivers``, ``couple``
     - Slow shared signals, and the channels that follow them.
   * - ``noise``
     - Per-channel noise while the scenario is active, replacing the noise
       the channel's record in ``simulation/seeds.yaml`` states.
       Write ``{<address>: {absolute: <sigma>}}`` for a sigma in the
       channel's unit. Write ``{<address>: {relative: <fraction>}}`` for a
       sigma that is a fraction of the reading.
   * - ``still``
     - ``all``, or a list of addresses and selections (see
       `Select readings to still`_). While the scenario is active, those
       readings serve without drift, couplings or noise; readout faults
       still apply.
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
       resumed session that reads the archive then sees the same story.
   * - ``requests``
     - Requests people filed before the scenario starts. `Requests`_ lists
       the fields.

Select readings to still
========================

Any scenario can still a family of readings by selecting it from the facility
file's own records. Each selection names a model or a place, and the build
resolves it to plain addresses:

.. code-block:: yaml

   still:
     - {model: <model>, engine_role: monitor}
     - {place: <place>, signal: <signal>}
     - <address>

- ``model``: channels a wiring record of that model names, or on a device of
  that model.
- ``place``: channels on that place or on a place under it.
- ``group``: channels on a device of that group.
- ``signal``: channels stating that ``signal``.
- ``engine_role``: channels whose wiring record has that engine role
  (``setpoint``, ``readback``, ``monitor`` or ``output``).
- ``plane``: channels whose wiring record has that plane.

A channel must match every key of a selection. The build stops on a
selection that names neither a model nor a place. It also stops on a
selection that matches no float channel. A matched channel that is not a
float is left out.

Archive events
==============

Each entry under ``archiver`` names a channel and its ``events``. Each event
has a shape and one position.

The ``shape`` is one of these:

- ``step``, with ``to``.
- ``ramp``, with ``to``.
- ``spike``, with ``amplitude`` and ``width``, a Gaussian sigma in seconds.
- ``burst``, with ``amplitude``, reached at the event and then decaying
  exponentially over ``decay_s``. An optional slower tail ``tail_decay_s``
  carries ``tail_share`` of it.
- ``loss``, with ``amount``, dropped at the event. Only the channel's top-off
  refills it.

The position is one of these:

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

Requests
========

``requests`` is a list. Each entry is one request, or a Notice, that a person
filed before the scenario starts:

.. code-block:: yaml

   - kind: machine_data
     title: Widen the HCM01 limit to 14 A
     text: The aperture study this week needs HCM01 at 14 A.
     sender: alice
     when: {days_ago: 1, time: "09:40:00"}
     origin: limits
     facts:
       channel: SR:MAG:HCM:01:CURRENT:SP
       attempted_value: 14.0
       violation_type: MAX_EXCEEDED
     thread:
       - author: carol
         when: {days_ago: 1, time: "10:05:00"}
         text: For how long, and does the magnet group agree?
     outcome:
       state: declined
       reason: Not during the study shifts.
   - kind: access
     subject: write_access
     text: I run the orbit response measurement on the study shift.
     sender: bob
     when: {days_ago: 1, time: "16:10:00"}
     origin: form

- ``kind``: ``publish``, ``access``, ``machine_data``, ``environment``,
  ``problem``, ``agent`` or ``notice``.
- ``title``, ``text``, ``sender`` and ``when`` are required. Every person is
  named by login. ``when`` is ``{days_ago, time}``, as in ``logbook``.
- ``facts``: ``{<name>: <scalar>}``, what was sent with the request.
- ``origin``: where it was filed from.
- ``subject``: ``write_access``, on an ``access`` request only: write access
  on the sender's login, as filed from the form's **Write access for this
  login**. It states no ``title``; the request is titled
  ``Write access for login <sender>``.
- ``thread``: the replies, each ``{author, when, text}``.
- ``outcome``: ``{state, when?, reason?, note?}``, left out while the request
  is open. ``state`` is ``declined``, ``closed``, ``withdrawn``,
  ``library_added`` or ``lifted``; ``declined`` needs a ``reason`` and
  ``closed`` a ``note``. A Notice's only outcome is ``withdrawn``. An outcome
  names no person: the deployment's host writes it.

No ``when`` lies before the request's own. The build stops on a malformed
entry and names its path.

On a deployment's first start, the requests of its default scenarios are
written as if each person had sent them, with their times counted back from
the start. Seeding checks each request whole against the deployment: every
login it names must be on the roster, the sender of a Notice must receive
requests, and a request with an outcome needs the deployment's host identity,
which writes it. A request that fails is skipped and logged. An open seeded
request is checked as a filed one: a start closes a ``write_access`` request
once the sender's login writes, and a Machine data request naming a channel,
an asked value and a liftable ``violation_type`` once the built limits admit
the value. A later start and ``osprey sim apply`` seed nothing. See
:doc:`/how-to/web-terminal/multi-user/requests`.

.. _scenario-channel-faults:

Channel faults
==============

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

A disconnected setpoint's readback is the disconnected reading. A setpoint
that is its own readback reads its demand and reports ``udf`` itself.

A channel fault holds in both venues of the simulator
(:ref:`va-two-venues`). ``offline``, a read that never answers, is not one of
these faults.

On an injection chain (:ref:`va-injection-chain`) a ``stuck`` or
``disconnected`` request starts no shot, and a ``frozen`` reading raises no
monitor event while the fault is active. Applying a scenario mid-shot
abandons the shot: the chain restarts at the new scenario's start state.
