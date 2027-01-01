.. _how-to-describe-your-facility:

======================
Describe your facility
======================

A deployment describes its facility once, as source files under
``facility/``. ``osprey build`` combines them into one facility file,
``build/facility.json``, and writes every file a service reads from it: the
channel finder's index, the limits database, the simulator's channel list, the
knowledge graph. Nothing else in the deployment lists a channel. The machine
facts can instead live in a
:doc:`machine repository </how-to/control-systems/machine-repository>`.

This page walks the tree a fresh ``osprey init --preset demo``
writes, file by file, then the three ways records get into it: by hand, from
an importer, and through a fix. What the build writes from the result is in
:doc:`/architecture/facility-file`.

The tree
========

.. code-block:: text

   facility/
     identity.yaml             who the facility is
     records/
       places.yaml             the facility's own tree of places
       devices.yaml            the devices
       channels.yaml           the control-system channels
       groups.yaml             named sets of devices
       relations.yaml          claims that two records are related
     vocabulary/
       classes.yaml            device classes the facility adds
       signals.yaml            signal roles the facility adds
     provenance/
       documents.yaml          the source documents records and claims cite
       policy.yaml             how the build ranks competing claims
       fixes.yaml              corrections to records another source states
     simulation/
       models.yaml             the simulation models and their wiring
       decks/                  the decks those models name
       behaviours.yaml         how a channel no model wires behaves when simulated
       measurement/<model>.yaml  the measurements a model allows
       scenarios/<name>.yaml   ways the simulated facility departs from the base scenario
     limits.yaml               the write limits
     machine_state.yaml        the channels a machine state saves and compares
     imported/<layer>/         records an importer wrote
     knowledge/                the facility knowledge pages
     ariel/vocabulary.yml      the logbook shorthand ARIEL expands
     benchmarks/               the channel-finder benchmark queries

Every file is optional. A deployment with no ``facility/`` at all builds
a facility with no channel, and each file added states more. The
demo preset ships all of them except ``provenance/fixes.yaml``, ``machine_state.yaml``
and ``imported/``; the hello-world preset ships
``identity.yaml``, ``records/channels.yaml``, ``limits.yaml`` and
``simulation/behaviours.yaml``.

Check the tree at any time, without writing anything:

.. code-block:: bash

   osprey facility validate
   osprey facility show
   osprey facility show SR:MAG:HCM:01:CURRENT:SP

``validate`` builds the tree and renders the main profile's views in memory.
It prints the errors of the first check that fails, one line each,
``facility: <kind>: <record kind> <id> — <detail>; fix: <remedy>``; a clean
tree prints its warnings the same way. ``show`` prints the identity, the
record counts, the models and the views; given an id it prints that record
with the layer and file each of its fields came from, the fields the build
filled and the fixes applied. Both are described in full under
:ref:`cli-osprey-facility`.

A tree in an older format is refused before anything is read. Run
``osprey upgrade`` (:ref:`upgrading-osprey`): it moves and rewrites the files,
and lists what it leaves to you. ``osprey init --revalidate`` refuses such a
tree too (:ref:`--revalidate <cli-osprey-init-revalidate>`).

Identity
========

``identity.yaml`` holds the facility's ``code`` and, optionally, its ``name``
and ``description``:

.. code-block:: yaml

   code: erf
   name: Example Research Facility
   description: A research facility with two instrument halls.

The ``code`` names the facility in the knowledge graph and in each simulated
model's status channel, ``<code>:SIM:<model>:STATUS``. Without the file the
code is the project name, folded to letters, digits and underscores. The ``name`` is what agents and panels
call the facility; a facility that states none is called by the project name.

The ``description`` is one sentence about what the facility is. The model that
names sessions and the one that drafts logbook entries are told the ``name``
and the ``description``, so their wording fits the facility. Without a
``description`` they are told the name alone. The change takes effect at the
next ``osprey build`` and restart.

Records
=======

The files under ``records/`` each hold a list of records of one kind.
Every record has an ``id``, and a record states only what its author knows:
a field left out is either filled by the build or stays absent.

**Places** are the facility's own tree. A place's id is its path,
``SR/SECT1`` under ``SR``; ``level`` is the facility's word for that depth.
A place with a ``span`` covers a stretch of one model's deck, from the
``from_marker`` element up to the ``to_marker`` element, or to the deck's end
without one. A device the deck puts inside it belongs to the deepest such
place, unless the device states its own ``place`` in an authored record or a
fix. A place only an importing layer states (``place_from: imported``) yields
to a span that is that place or lies inside it, and stands under a span that
holds it or where none holds the device; any other span holding the device
contradicts it, and the build stops ``place-conflict``. A device still without
a place takes the one its ``located_in`` claims name (``place_from:
relation``) when no claim on its key is ``contested`` and the accepted claims
that are not coarse all name one place; the claim's unit is not copied.

.. code-block:: yaml

   - id: SR/SECT1
     level: sector
     span:
       model: SR
       from_marker: SECT1
       to_marker: SECT2

**Devices** name a ``class``, either one of the shared vocabulary's classes
(``Quadrupole``, ``BeamPositionMonitor``, ``Gauge``) or one the facility adds
in ``vocabulary/classes.yaml``. A device may state its ``place``, a ``label``, other
``names`` people use for it, and a position: ``s`` in metres along the deck of
its ``model``. A device a model wires takes its position from the deck.

A detector, such as a multichannel analyser, is a device a plan starts and
then reads. It states ``acquire``, the command on it that starts an
acquisition (its status states ``idle``), and ``results``, the readbacks on it
that hold what it measured. Its id is its name in plans; neither the id nor a
result's address holds ``/`` or ``.``, since a run records under those names.

.. code-block:: yaml

   - id: ES1-MCA01
     class: Detector
     place: ES1
     acquire: ES1:DET:MCA:01:ACQUIRE:SP
     results:
     - ES1:DET:MCA:01:COUNTS:RB
     - ES1:DET:MCA:01:SPECTRUM:WAVEFORM

**Channels** are the control-system addresses. A channel's id is its full
address, written exactly as the control system serves it; no part of the
address means anything to OSPREY. One ending is refused: an address must not
end in ``.VAL``. That names the value field of the record before it, and the
simulator already answers under ``<record>.VAL`` for every record, so state
the record. A setpoint may be a command: a channel
written to start something, such as a reset, rather than to hold a value. The
build marks it ``command: true`` when its ``signal`` is a command word or a
model's engine marks it (:doc:`/reference/contracts/facility-kinds`). Its
readback is its status, the channel that reports when what the command started,
its act, is over; the fields ``idle`` and ``timeout_s`` say what the status reads
while nothing runs and how long an act may take, so a write of the command can
wait until the act is over, and a plan triggers such a command rather than
setting it (:doc:`/how-to/bluesky/write-plans`). What a channel is comes from
its fields:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Field
     - Meaning
   * - ``role``
     - ``setpoint``, ``readback`` or ``none``. Absent means readback.
   * - ``pair``
     - On a setpoint, the address of its readback. Absent, the build pairs the
       setpoint with the readback that shares its ``on``, or its
       ``endpoint_of``, or neither, and whose signal names the same quantity
       (``gap_setpoint`` with ``gap_readback``). It does so only when exactly
       one setpoint and one readback of that quantity share it, no stated
       ``pair`` names the readback, and the two agree in ``value_type``,
       ``options`` and ``shape`` (a command and its status need not); else it
       pairs the setpoint with itself. A setpoint and readback whose signals
       name one quantity must agree in those three, stated or derived; a
       command and the status it reads back on, or a pair whose quantity no
       signal states, may differ. Several setpoints may name one readback (a
       set and a reset command read back on one channel). The simulation
       drives a readback from its setpoint only where exactly one setpoint
       names it, the two agree in type and the readback states no ``idle``;
       any other readback it drives from no setpoint. The readback's behaviour ``follows`` changes that for one pair
       (see Behaviours).
   * - ``tolerance``
     - On a float setpoint, how close its readback must come before a move
       counts as done: ``{absolute: <x>}`` in the channel's unit or
       ``{relative: <fraction>}`` of its behaviour's ``start``. The setpoint and
       its readback must both state a ``unit``. An address under the
       ``also`` of a wired channel settles within the tolerance of that
       channel's ``address`` and states none of its own.
   * - ``idle``
     - On a readback a command pairs with, its status: what it reads while no
       act runs, typed by the channel: a label on a bool or enum channel, an
       integer on an int, a number on a float, text on a string; a waveform
       channel is never a status. Several commands may share one status. A status that states ``idle``
       is never followed: ``follows`` naming a setpoint on it stops the build
       with ``command-invalid``. In the simulator, the status's behaviour
       ``responds`` plays the act (see Behaviours).
   * - ``timeout_s``
     - On a command whose status states ``idle``: the longest one act may
       take, in seconds. A command and its status state the two together.
   * - ``start_window_s``
     - On a command that states ``timeout_s``: how soon its status leaves
       ``idle`` after a write, in seconds, at most ``timeout_s``. A status
       still ``idle`` after it means the act had no effect; absent, that is
       known only once ``timeout_s`` has passed.
   * - ``started_by``
     - On a setpoint whose move a command starts, such as a stage's target
       and its GO: the command's address. The command states ``timeout_s``,
       its status states ``idle``, and no other setpoint names it. In the
       simulation the setpoint's readback moves when the command is written;
       the build stops when a simulated model wires the setpoint.
   * - ``stopped_by``
     - On a setpoint that states ``started_by``: the command that stops its
       move. A run that stops while the move is unfinished writes it 1, as the
       run's owner, through the same checks as every write; several setpoints
       may share one. A stop that resets itself states ``confirm: false`` on
       its limits record.
   * - ``on``
     - The one device or place the channel belongs to, ``{device: <id>}`` or
       ``{place: <id>}``. Absent, the channel belongs to nothing.
   * - ``endpoint_of``
     - The devices that share the channel, for a supply feeding several. A
       supply that feeds several magnets beside their own supplies is an
       input of each magnet's wiring record and keeps ``endpoint_of``.
   * - ``signal``
     - A signal role of the shared vocabulary, such as ``current_setpoint`` or
       ``gap_readback``. A facility cannot add one.
   * - ``unit``, ``description``
     - Free text. A channel that states no description and names a signal is
       given one composed from its owner, its signal and its unit.
   * - ``label``, ``names``
     - The one name a person reads for the channel, and other names in use.
   * - ``tags``
     - Free words. ``in_context`` narrows the in-context channel-finder index
       to the tagged channels.
   * - ``value_type``
     - ``float``, ``int``, ``bool``, ``enum``, ``string`` or ``waveform``.
       Absent means float.
   * - ``options``
     - The labels of a ``bool`` or ``enum`` channel.
   * - ``shape``
     - The dimensions of a ``waveform`` channel.
   * - ``precision``
     - Optional, on float channels only: an integer from 0 to 17, the number
       of decimals a display shows. The simulator serves it as the channel's
       display precision on both Channel Access and PVAccess, and serves a
       float channel that states none with 4.
   * - ``former_addresses``, ``attributes``
     - Addresses the channel was known by, and a free map carried verbatim.

.. code-block:: yaml

   - id: SR:MAG:QF:01:CURRENT:SP
     role: setpoint
     pair: SR:MAG:QF:01:CURRENT:RB
     tolerance:
       absolute: 0.01
     on: {device: SR/QF01}
     unit: A
     label: focusing quadrupole current setpoint
     description: Focusing quadrupole current setpoint

**Groups** are named sets of devices: an id, a ``description`` in the
facility's words and the ``members``. A group says which devices belong
together; what a channel means stays on the channel. Its ``kind`` is
``family`` (the default: devices of one sort, described by the group) or
``section`` (things that belong together, such as a vacuum section). Only a
family is a channel-finder Family and gives its members their purpose text.

**Relations** are claims, one per source, that two records are related: a
``type``, a ``subject`` and an ``object``, each naming one device, place or
group. The build writes each claim's ``standing``: ``accepted``, ``contested``
when claims state different objects and none ranks first, or ``superseded``;
and ``contests``, the ids of the claims it disagrees with, when there are any.
A claim stops the build with ``relation-invalid``, naming the claim, on any of
seven conditions:

* an end names no device, place or group;
* an end names more than one of them;
* an end gives ``unit`` but names no place;
* an end names a kind the type does not allow there;
* ``basis: inferred`` comes without its ``rule``;
* a required attribute is missing;
* the subject and object name the same end, port included.

``provenance/policy.yaml`` ranks competing claims by the kind of document they cite, as
declared in ``provenance/documents.yaml``: ``relations.precedence`` lists kinds per
relation type or as ``default``. Between claims whose documents rank the same,
a stated claim breaks the tie over an inferred one unless
``stated_over_inferred: false``. Without a policy, competing claims stay
``contested``.

Claims reach the knowledge graph as edges between their ends, by standing: an
accepted claim is a plain edge, a contested one a separate contested edge, a
superseded one no edge. Each claim is also a node carrying its source, so a
query can go from an edge to the document behind it
(:ref:`reference-facility-graph`).

``vocabulary/classes.yaml`` adds device classes the shared vocabulary lacks, each as the
child of an existing class:

.. code-block:: yaml

   - class: Undulator
     parent: Magnet
     aliases: [insertion device, ID]

The vocabulary names a stage's ``position_setpoint``, ``position_readback``,
``move_command``, ``move_status`` and ``stop_command``, and a detector's ``acquire_command``
and ``acquire_status``; a facility states its own only for what it lacks.

``vocabulary/signals.yaml`` adds signal roles the vocabulary lacks; one it already has is
refused:

.. code-block:: yaml

   - name: taper_setpoint
     aliases: [gap taper]
     description: Commanded gap difference between an undulator's two ends.
   - name: bootloader_version_readback
     description: Bootloader version a controller reports.
     nameplate: true
   - name: trip_level_readback
     description: Level at which a protection circuit trips.
     title: Trip

``nameplate: true`` marks a signal that names the unit it is read from rather
than its state; a device card shows such a signal with what the device is,
never as a key tile. The vocabulary's own ``model_readback``,
``serial_number_readback`` and ``firmware_version_readback`` are marked so.

``title`` is the short word a screen names the signal by, on a tile or a value
row; with none, the signal's name stands. The vocabulary titles its general
signals with the operator's word: ``Current``, ``Setpoint``, ``Voltage``,
``Ramp rate``, ``On command``, ``Strength`` (a multipole's normalized
strength), ``Kick`` (a corrector's angle), and ``Lolo``, ``Lo``, ``Hi``,
``Hihi`` for the temperature alarm limits. A ``channel_roles.csv`` row's ``label`` wins over it.

Layers
======

Records reach the build from several sources at once, and each source is a
*layer*. ``records/``, ``simulation/models.yaml``, ``simulation/behaviours.yaml`` and ``simulation/measurement/``
are the layer ``authored``; each directory under ``imported/`` is the layer of
that name. A layer states only
the fields its source states.

The build merges the layers field by field: per record and per field it takes
the one value any layer states. Two layers stating different values for one
field stop the build with ``layer-conflict``, naming the record. A ``set`` fix
settles it (see `Fixes`_). A group's ``members`` are the exception: the group
carries every member any layer states, and layers that state different members
get a ``members-disagree`` warning naming which source states which member,
until they agree or a ``set`` fix names ``members``. A place's or device's
``scheme_names`` are joined too, so a layer can add a name to a record another
layer states; one name in one scheme that two layers state with different
content is still a ``layer-conflict``.
A wiring record's ``inputs`` and ``reads`` are joined as well, so a layer can
add a channel to a record another layer states: the hand-kept
``simulation/models.yaml`` adds a second read, or a further input after the
setpoint, to a quantity an imported layer wires, and the build says nothing.
Two layers that contradict each other still stop the build with
``layer-conflict``: one address stated with a different ``calibration``,
``weight`` or ``also``, or ``inputs`` that start with different addresses.
A layer that adds an input therefore restates the setpoint first, puts its own
channel after it, and states which input is the record's ``setpoint``, as
every record of several inputs does.
Where an imported layer wires ``inputs: [{address: QD:SP}]``, the hand-kept
file adds a trim like this:

.. code-block:: yaml

   - name: SR
     wiring:
       - element: QD
         setpoint: QD:SP         # stays the quantity's own setpoint
         inputs:
           - address: QD:SP      # the record's setpoint, as the import states it
           - address: TRIM:SP    # the input this layer adds

With ``TRIM:SP`` alone under ``inputs``, the build stops and names both
addresses; without ``setpoint`` it stops. The build does not notice a layer that still wires a channel another layer has
stopped wiring, as long as the channel record exists.
A channel's behaviour (``simulation``, which ``simulation/behaviours.yaml`` states too) is joined
per key: one layer may state ``follows`` and another the behaviour's values, and
only one key two layers state differently is a ``layer-conflict``.

A place, device, channel or group record may say what the fields it states rest
on. ``basis: inferred`` with a ``rule`` says a named rule derived them, not a
source; with neither, they are stated. A producer that pairs channels by their
names writes such a layer:

.. code-block:: yaml

   # facility/imported/names/channels.yaml
   - id: BR:DIAG:TV:01:PADDLE:SP
     pair: BR:DIAG:TV:01:PADDLE:RB
     basis: inferred
     rule: an SP channel pairs with the RB channel of its name

The two words are no fields of the record: the build keeps them in the
provenance entry of that layer's file. Screens mark such a field inferred,
unless another layer states the same value outright. A record's fields all rest
on one basis, so a layer that states some fields and infers others writes them
as two layers.

The importers are ``osprey facility import mml``,
``osprey facility import list`` and ``osprey facility import relations``.

A MATLAB Middle Layer export
----------------------------

``osprey facility import mml`` reads a MATLAB Middle Layer export into
``facility/imported/mml/``. From the export to a simulated model it is five
steps; each is described in :doc:`/how-to/import-mml-export`.

1. **Export.** ``osprey facility import mml --print-exporter > mml_export.m``
   prints the exporter. Run it in MATLAB once per sub-machine.

2. **Draft the mapping.** The first run of
   ``osprey facility import mml <stem>.ao.json`` writes
   ``imported/mml/mapping.yaml`` and stops with ``import mml: mapping-draft``.
   The mapping holds every decision the export does not state.

3. **Review the mapping.** Replace every ``null``. Four top-level blocks are
   required: ``models`` (what each exported system is called as a model),
   ``section_order``, ``families`` and ``directions`` (whether each field is
   ``read`` or ``write``). Each family states its ``aliases``,
   ``description``, ``provenance``, ``channels`` and ``fields``, and may
   state a ``class``, its ``devices``, a ``rename`` and the ``branch`` a new
   class extends. Three top-level blocks are optional: ``facility`` (the
   identity the first import seeds), ``branches`` (device classes the
   mapping adds, each with its ``parent``) and ``judgments``. Where the
   export leaves a family's shape open, ``judgments:`` carries one slot per
   question: a channel row beyond the family's devices (``drop``, ``device``
   or ``{field: <name>}``), a device no channel binds (``drop`` or ``keep``),
   and a channel shared across devices (``keep_all`` or an owning device).

4. **Wire the model.** Each model's ``wiring`` block in the mapping lists the
   families the model drives or reads. Per family it names the
   ``element_field``, the family field the model wires; ``engine``, the deck
   attribute, index or axis the field acts on; and ``calibration``,
   ``linear`` or ``table``. From it the import writes one wiring record per
   quantity of a device into ``imported/mml/models.yaml``, a setpoint and its
   readback together, and the deck it serves, its
   wired elements renamed, into ``imported/mml/decks/<model>.json``;
   ``osprey build`` copies both into the simulator view the simulator serves.

5. **Accept.** Run ``osprey facility validate``. For each model whose export
   carried a response matrix it compares that matrix with the one the
   imported model computes and prints one ``response check <model>: …`` line.
   A failing check exits 1. A passing one is the acceptance: the calibrations,
   nominals and element bindings of the imported model agree with the machine
   the export was sampled on.

The record files under ``imported/mml/`` belong to the import and are
rewritten by every run; ``mapping.yaml`` is yours and is only drafted when
absent. The import also creates ``limits.yaml``, ``simulation/behaviours.yaml``,
``identity.yaml``, ``simulation/measurement/<model>.yaml`` and ``simulation/scenarios/readout.yaml``
when they do not exist, and never rewrites them afterwards. It creates
``vocabulary/classes.yaml`` when absent; when the file exists, the import appends only
the classes it lacks and leaves its rows as written. It replaces a bundled
facility, saying so in one line, and refuses only hand-written records of the
kinds it writes, naming each file. That refusal guards the first import: once
an imported layer exists, records you write by hand beside it stay through
every later import, and the build combines them with the layers.

A channel list
--------------

``osprey facility import list FILE`` reads a CSV of channel addresses into
``facility/imported/list/``. A header row names ``address`` and any of
``role``, ``pair``, ``device``, ``place``, ``unit``, ``description``,
``tags``, ``s`` and ``model``; a file with no ``address`` column holds one
address per line.

.. literalinclude:: examples/facility/channels.csv
   :language: text
   :caption: channels.csv

The files under ``imported/list/`` belong to the import and are replaced by
each run, so they are never edited by hand: a correction goes into the CSV or
into ``provenance/fixes.yaml``. Each device a row names is written to
``imported/list/devices.yaml``, with its ``s`` where a row gives one; a
``model`` column names the model whose deck ``s`` is measured along. A
misspelt ``device`` cell makes a device of its own: when other sources declare
devices too, the import prints a line naming those only the list declares. The
list import runs the same step as every format: it replaces a bundled facility
and refuses only hand-written channel and device lists, so it still positions
a list against your own deck, models and places.

.. _how-to-describe-your-facility-relations:

Relation tables
---------------

``osprey facility import relations TABLE --layer NAME`` reads relation claims,
from a cable schedule or a rack list, into ``facility/imported/<NAME>/``.
``TABLE`` holds the claims; three optional tables hold what the claims lean on.
Each is UTF-8 CSV with a header row naming its columns in any order; an empty
cell is absent.

.. list-table::
   :header-rows: 1
   :widths: 16 16 22 46

   * - Table
     - Option
     - Required columns
     - Optional columns
   * - claims
     - ``TABLE``
     - ``type``, ``subject``, ``object``
     - ``subject_kind``, ``object_kind`` (``device``, ``place`` or ``group``;
       empty means ``device``), ``subject_port``, ``object_port``,
       ``object_unit``, ``attrs`` (``key=value`` pairs separated by ``;``),
       ``basis``, ``rule``, ``subject_class``, ``object_class``
   * - names
     - ``--names``
     - ``thing``, ``name``, ``scheme``
     - ``basis``, ``rule``
   * - places
     - ``--places``
     - ``place``
     - ``within``, ``basis``, ``rule``
   * - members
     - ``--members``
     - ``group``, ``member``
     - ``member_kind``, ``group_kind`` (``family`` or ``section``)

Every table also takes the citation columns ``document``, ``version``,
``state``, ``locator`` and ``imported`` (an ISO date). ``basis: inferred``
needs a ``rule``. Against the demo preset, these three tables put two booster
focusing quadrupoles on one new supply in a new rack:

.. code-block:: text
   :caption: cables.csv

   type,subject,object,object_kind,object_class,document,version,locator
   powered_by,BR/QF01,BR/QF-PS,,PowerSupply,PS-LIST,C,p. 4
   powered_by,BR/QF02,BR/QF-PS,,,PS-LIST,C,p. 4
   located_in,BR/QF-PS,RK01,place,,PS-LIST,C,p. 2

.. code-block:: text
   :caption: racks.csv

   place,within,document,version
   RK01,BR,PS-LIST,C

.. code-block:: text
   :caption: names.csv

   thing,name,scheme,document
   BR/QF-PS,PS-QF-B,cable-schedule,PS-LIST

.. code-block:: bash

   osprey facility import relations cables.csv --layer cables --places racks.csv --names names.csv

Each end and name resolves against the whole facility except the layer being
replaced. The rules:

* **Stubs.** A device end the facility lacks is created as a stub only when its
  row states ``subject_class`` or ``object_class``, a class of the facility or
  the shared vocabulary; one row's class holds for every row naming that
  device. ``--stub-unknown`` stubs a class-less end as ``Unidentified``, and
  the build reports such stubs with ``relation-stub``. Without either, the row
  is refused, so a misspelt name stops the import. Place and group ends are
  never stubbed.
* **Places.** ``within`` names an authored place or one the places table
  creates, never one another imported layer creates, so where a layer puts a
  place does not depend on import order. A place's id is its path,
  ``BR/RK01`` above, so one name may repeat under several parents. The build
  reports a place created top-level with no citation with ``place-unplaced``.
* **Members.** The members table creates a group no other source has. A row
  naming a member another source's group lacks adds it: the layer then states
  that group too, with every member its rows name.
* **Names.** The names table names any device or place. For one the authored
  file or another layer states, the layer writes a record carrying only the
  id and the names, and the build joins them with the names the other sources
  state. A name for a group is refused: a group has no ``scheme_names``.
* **Ids.** A claim's id is ``<NAME>/<type>/<hash>``. The hash covers the type,
  both ends (in either order for a symmetric type), the ports, the type's key
  attribute and the cited document, never its version, locator or
  ``imported`` date: a new revision of the schedule keeps every id. A
  symmetric row written reversed, or a repeated row, is one claim; one fact
  cited from two documents is two claims. The import never stamps a date of
  its own.

The layer is replaced whole: ``relations.yaml``, ``devices.yaml`` (the stubs),
``places.yaml`` and ``groups.yaml``, each written only when it holds a record,
and a byte copy of each table. A file of the previous run this one does not
write is removed. Nothing outside ``imported/<NAME>/`` changes: unlike the
other importers, it neither replaces a bundled facility nor refuses
hand-written records. A refused row prints one ``source-invalid`` line, every
refusal is reported and the import writes nothing. The layer name matches
``[a-z0-9][a-z0-9_-]*`` and is not ``authored``, ``list`` or ``mml``.

Fixes
=====

``provenance/fixes.yaml`` corrects a record another source states, without editing that
source. Each fix names a record and gives the reason. These two correct the
channel list above:

.. code-block:: yaml

   fixes:
     - op: set
       kind: channel
       id: SR:MAG:QF:01:CURRENT:SP
       fields: {description: Focusing quadrupole current setpoint}
       was: {description: {list: Focusing quadrupole current}}
       why: The list's description leaves out that this is the setpoint.
     - op: add
       kind: device
       id: QF02
       record: {class: Quadrupole}
       why: Missing from the list.

``set`` replaces the fields it names, each whole; ``add`` adds a record;
``drop`` removes one. ``kind`` is ``place``, ``device``, ``channel``,
``wiring``, ``group``, ``model`` or ``relation``; a wiring record is named by
the id the build gives it (:ref:`facility-models-and-decks`). A ``set`` states under ``was`` the value
each layer held when the fix was written. When ``was`` is missing, or a later
import changes that value, the build stops with ``fix-stale`` and prints the
corrected fix to paste in its place, so a fix never silently outlives the fact it corrected. The result
does not depend on the order of the fixes.

``osprey facility show <id>`` lists the fixes applied to a record.

Limits
======

``limits.yaml`` holds the write limits, one record per channel. The
demo preset ships this one:

.. literalinclude:: ../../../src/osprey/templates/facilities/example/limits.yaml
   :language: yaml
   :caption: limits.yaml
   :start-after: Delete this line to make the file yours.

A float or int setpoint record with both ``min_value`` and ``max_value`` is
writable within them; ``writable: true`` on one without both bounds stops the
build. A bool, enum, string or waveform setpoint carries no bounds and is
writable when its record says ``writable: true``. For such a channel the limits
check decides only whether it may be written; which values it takes is decided
by the control system. ``max_step`` bounds a single change; ``writable: false``
blocks every write; ``confirm: false`` turns off the re-read after a write. A
record that does not state ``confirm`` is written ``confirm: true``, and
``confirm: false`` on a command that states ``timeout_s``, whose status confirms
the write. On such a command, stating ``confirm: true`` stops the build:
``osprey_connectors.command.fire`` writes such a command with
the re-read off and confirms it by waiting for its status
(:doc:`/reference/contracts/connectors`).

``osprey build`` renders the records into ``build/data/channel_limits.json``,
the file the connector's reference monitor and the runtime's limits check
enforce on every write. That file is an output: a profile that ships its own stops the build. The file
holds the records of ``limits.yaml`` and nothing else. What happens to a
channel with no record is the deployment's choice,
``control_system.limits_checking.mode``: under ``exclusive`` the limits file
is the complete list of writable channels and a channel without a record is
refused; under ``optional`` a channel without a record is written with no
limits. The hello-world and demo presets ship ``optional``.

Machine state
=============

``machine_state.yaml`` lists the channels whose values the machine-state app
saves and compares, for example to find what changed over a shutdown. The
``limit`` of an entry is the change that still counts as the same; it has nothing
to do with ``limits.yaml`` or with a setpoint's ``tolerance``.
:ref:`how-to-machine-state` has an example and says how to choose the channels.

Behaviours
==========

``simulation/behaviours.yaml`` says how a channel behaves in the simulator,
keyed by address. The preset's booster current starts at
1.2 mA with Gaussian noise (its ``gate`` key, described below, is left out
here):

.. code-block:: yaml

   BR:DIAG:DCCT:01:CURRENT:RB:
     start: 1.2
     noise:
       absolute: 0.01

``start`` is the value the channel starts at; ``noise`` is Gaussian, ``{absolute:
<sigma>}`` in the channel's unit or ``{relative: <fraction>}``, a fraction of
the reading;
``drift`` is ``{amplitude, period_s}``; ``clamp`` is ``[low, high]``;
``linear`` makes the value a weighted sum of other channels. The build stops
with ``behaviour-invalid`` when a start value, stated or taken from the deck,
lies outside the ``min_value`` and ``max_value`` of the channel's limits
record, or when a readback's noise (a relative one taken at the start value)
and drift can carry it past the ``tolerance`` of its setpoint.

A channel a model wires has one source for its value, the model, so its
behaviour may not give it another. ``noise``, ``drift``, ``clamp`` and
``alarm_limits`` act on the model's value and are accepted, as is ``follows``,
which leaves that value alone. Every other key stops the build with
``behaviour-invalid``. Remove the key, or take the channel out of the model's
wiring to simulate it from its behaviour.

``alarm_limits`` gives a float channel its warning and alarm limits, each
``[low, high]`` in the channel's unit; either side may be null. Each read then
carries the alarm severity that follows from the value read, noise included,
as on an EPICS analog record: a reading at or beyond an ``alarm`` side is in
MAJOR alarm (``LOLO`` or ``HIHI``), one at or beyond a ``warning`` side in
MINOR alarm (``LOW`` or ``HIGH``), and any other reads ``NO_ALARM``. A channel
without ``alarm_limits`` raises no limit alarm. The preset's sector 3 vacuum
gauge reads above its warning limit, so it is in MINOR alarm:

.. code-block:: yaml

   SR:VAC:GAUGE:SR03:PRESSURE:RB:
     start: 4.0e-09
     alarm_limits:
       warning: [null, 2.0e-09]
       alarm: [null, 1.0e-08]

A behaviour states ``warning``, ``alarm`` or both. The build stops with
``value-invalid`` when a band states neither side, when its low is not below
its high, when an ``alarm`` side lies inside the ``warning`` band, or when the
channel is not a float.

A waveform's start value may be long: a table of some hundred thousand
samples is a megabyte of YAML. ``start_file`` names a text file that holds
it, by its path relative to the facility tree, in place of ``start``:

.. code-block:: yaml

   ES1:DET:MCA:01:SPECTRUM:WAVEFORM:
     start_file: simulation/values/mca_spectrum.csv

The file holds the channel's numbers in the order an inline list has,
separated by commas or white space; a line that starts with ``#`` is skipped.
The facility file keeps the path, and the simulator starts the channel at the
file's numbers. The build stops with ``behaviour-invalid`` when the path leaves the
facility tree, names no file there, or sits beside ``start`` or on a wired
channel, and with ``value-invalid`` when the channel is no waveform, the file
holds a word that is no finite number, or it holds another count of numbers
than the channel's ``shape`` takes.

A waveform channel holds 64-bit floats unless its record states
``element_type``: one of ``float64``, ``float32``, ``uint8``, ``int8``,
``uint16``, ``int16``, ``uint32`` and ``int32``. The simulator serves the
channel in that type. A spectrum of counts, each a 32-bit unsigned integer,
as its channel record:

.. code-block:: yaml

   - id: ES1:DET:MCA:01:SPECTRUM:WAVEFORM
     'on': {device: ES1-MCA01}
     signal: spectrum_readback
     value_type: waveform
     element_type: uint32
     shape: [1024]

and its behaviour, which names an array file:

.. code-block:: yaml

   # the same channel, its start value from an array file
   ES1:DET:MCA:01:SPECTRUM:WAVEFORM:
     start_file: simulation/values/mca_spectrum.npy

A ``start_file`` whose name ends in ``.npy`` is a NumPy array file, as
``numpy.save`` writes it. The build reads its header only and copies the file
into the simulator view, so a camera frame of a million pixels is never a list. The
simulator holds a waveform that states ``element_type`` as an array of that
type, at the cost of its bytes, and channels whose behaviours name the same array
file hold one array between them until one of them is written. The
file's array has the channel's ``shape``, or one dimension of as many
elements, and the channel's ``element_type``; the build stops with
``value-invalid`` when it has another, or when the file is in Fortran order,
in another byte order than the machine's, holds Python objects or records, or
is cut short. A text file or an inline ``start`` sets a typed waveform as
well: for an integer type every number is whole and inside the type's range,
or the build stops with ``value-invalid``. ``pulse`` on a waveform of an
integer type stops the build with ``behaviour-invalid``, and ``noise`` and
``drift`` are for float channels, not waveforms. A client's write to a typed
waveform is refused whole when one element is no whole number or lies outside
the type's range; nothing is wrapped.

``pulse`` gives a waveform channel its trace. It names two other channels:
``driver``, whose reading scales the trace, and ``enable``, which switches it
on. The trace's shape is fixed in code, not in the behaviour; with ``enable`` off
the trace is flat zero. The preset's septum current waveform:

.. code-block:: yaml

   SR:MAG:SEPTUM:01:CURRENT:WAVEFORM:
     pulse:
       driver: SR:MAG:SEPTUM:01:CURRENT:SP
       enable: SR:MAG:SEPTUM:01:STATUS:ON

``stream`` makes a waveform channel post like a detector that acquires: the
simulator posts it again ``rate_hz`` times a second at the value it holds, so
a client's monitor receives every post although the frame never changes.
``enable`` names a bool channel, typically the setpoint that starts the
acquisition, that switches the posts: while it reads its first label nothing
is posted and the last frame stays readable, and when it reads its second
label again the posts resume. A stream that names no ``enable`` is always
posted. The enable channel starts at its own behaviour's ``start``, so a bool
channel with no behaviour starts the stream switched off. ``counts`` on an int
channel names such a waveform, and the channel then reads the number of its
posts since the simulator started or was last reset. The counter is a channel
of its own:

.. code-block:: yaml

   - id: ES1:DET:MCA:01:FRAMES:RB
     'on': {device: ES1-MCA01}
     value_type: int

and the two behaviours state the stream and what counts it:

.. code-block:: yaml

   ES1:DET:MCA:01:FRAMES:RB:
     counts: ES1:DET:MCA:01:SPECTRUM:WAVEFORM
   ES1:DET:MCA:01:SPECTRUM:WAVEFORM:
     start_file: simulation/values/mca_spectrum.npy
     stream:
       rate_hz: 1
       enable: ES1:DET:MCA:01:ACQUIRE:SP

The counter, the ``uniqueId`` of the array PVAccess carries and the monitor
events a client receives after its first are the same number. Posts fall on a
grid of the rate counted from the epoch, so a stream switched on between two
grid points first posts at the next one. The simulator in a container posts
streams, and in process only with ``evolve: true``; without it the waveform
holds its value and the counter reads 0. A channel that ``counts`` is left out of the
generated archive history, which records no posts; the archive recorder samples
it like any other int channel.

The build stops with ``value-invalid`` when ``stream`` sits on a channel that
is not a waveform, ``rate_hz`` is not a number above 0, or ``enable`` is not an
unwired bool channel; and when ``counts`` sits on a channel that is not an
int. A waveform of more than 100,000 elements is posted at most 2 times a
second: a higher ``rate_hz`` on one stops the build with ``value-invalid``,
since every post copies the whole array to each client that monitors it. The
two numbers are ``STREAM_LARGE_ELEMENTS`` and ``STREAM_LARGE_MAX_RATE_HZ`` in
``osprey_facility.validate``. The build stops with ``behaviour-invalid`` when
``stream`` sits beside ``pulse`` or on a channel a model wires, and when
``counts`` sits beside ``start``, on a setpoint, on a channel a model
wires, or names a channel whose behaviour states no ``stream``.

``frame`` makes such a stream post a picture that is computed at each post,
as a camera on a screen shows the beam that hits it. It sits beside ``stream``
on a waveform channel of two dimensions (``shape: [rows, columns]``) and an
integer ``element_type``. The picture is a background, plus a spot, plus
noise, cut to the range from 0 to ``ceiling`` and cast to the element type.
A camera, the bool channel that says whether its screen is in, and the
channels that state the beam:

.. code-block:: yaml

   - id: ES1:DET:CAM:01:IMAGE:RB
     'on': {device: ES1-MCA01}
     value_type: waveform
     element_type: uint16
     shape: [480, 640]
   - {id: ES1:DET:CAM:01:SCREEN:IN, 'on': {device: ES1-MCA01}, value_type: bool}
   - {id: ES1:DIAG:BEAM:01:X:RB, 'on': {device: ES1-MCA01}, unit: mm}
   - {id: ES1:DIAG:BEAM:01:Y:RB, 'on': {device: ES1-MCA01}, unit: mm}
   - {id: ES1:DIAG:BEAM:01:SIZE:X:RB, 'on': {device: ES1-MCA01}, unit: mm}
   - {id: ES1:DIAG:BEAM:01:SIZE:Y:RB, 'on': {device: ES1-MCA01}, unit: mm}
   - {id: ES1:DIAG:BEAM:01:CHARGE:RB, 'on': {device: ES1-MCA01}, unit: nC}

and the camera's behaviour:

.. code-block:: yaml

   ES1:DET:CAM:01:IMAGE:RB:
     stream:
       rate_hz: 2
     frame:
       background:
         file: simulation/values/cam_dark.npy
         alternatives:
           - used_while: {ES1:DET:CAM:01:SCREEN:IN: 'TRUE'}
             file: simulation/values/cam_screen.npy
       spot:
         shown_while: {ES1:DET:CAM:01:SCREEN:IN: 'TRUE'}
         centre: {x: ES1:DIAG:BEAM:01:X:RB, y: ES1:DIAG:BEAM:01:Y:RB}
         size: {x: ES1:DIAG:BEAM:01:SIZE:X:RB, y: ES1:DIAG:BEAM:01:SIZE:Y:RB}
         intensity: ES1:DIAG:BEAM:01:CHARGE:RB
         counts_per_unit: 200000
         length_per_pixel: {x: 0.02, y: 0.02}
         centre_pixel: {x: 320, y: 240}
         flip: {y: true}
       noise: 4.0
       ceiling: 4095

Every part is optional:

- ``background`` names the array file under the picture, a ``.npy`` file of
  the channel's shape and element type, as ``start_file`` names one. Each
  of its ``alternatives`` names another file and, as ``used_while``, the one
  bool or enum channel and the label it reads while that file is used; the
  first alternative whose channel reads its label is taken, else ``file``. A
  frame with no ``background`` starts from zeros.
- ``spot`` is a Gaussian. ``centre`` and ``size`` each name a float or int
  channel along ``x`` and along ``y``; the size is the rms. ``intensity``
  names the channel of any number that scales the spot, such as a charge, and
  ``counts_per_unit`` is the counts of the whole spot per unit of it, spread
  over the pixels the spot covers. ``length_per_pixel`` is the length one
  pixel covers along ``x`` and ``y``, in the unit of the centre and size
  channels. ``x`` runs along a row, from column to column, and ``y`` from row
  to row; ``flip`` turns either. ``centre_pixel`` is the column (``x``) and
  row (``y``), counted from 0, where a beam at 0, 0 sits, the middle of the
  picture unless stated. ``shown_while`` names the one channel and label the
  spot is drawn under; without it the spot is always drawn. No spot is drawn
  while a size or the intensity is not above 0.
- ``noise`` is the rms, in counts, of the noise added to every pixel.
- ``ceiling`` is the most a pixel holds, 4095 for a 12-bit camera in a 16-bit
  word; without it the most the element type holds.

Unlike the channels a ``pulse`` or a ``gate`` reads, the channels a ``frame``
names may be ones a model wires, so the intensity can be the charge a
simulated injection chain delivers. The picture is computed once per post and
shown until the next, so a monitor's post and a later read of it are equal.
The noise of a pixel is a function of the channel, the instant of the post
and the pixel alone: the same post in another run is the same picture.
Without noise, a post whose background and spot are those of the post before
is the same array again, and the spot is computed on the pixels within five
sizes of its centre alone. While the stream is switched off the channel shows
its last picture. In process without ``evolve``, where nothing posts the
stream, a read shows the picture of the grid point before it. The rate limit
on a large waveform holds for a ``frame`` as for any stream.

The build stops with ``value-invalid`` when ``frame`` sits on a channel that
is no waveform of two dimensions and an integer type, a background file is
not the channel's array, a ``used_while`` or ``shown_while`` is not one bool
or enum channel with one of its labels, a centre, size or intensity channel
is not float or int, ``counts_per_unit`` or a ``length_per_pixel`` is not
above 0, ``noise`` is below 0, or ``ceiling`` is not between 1 and the most
the element type holds. It stops with ``behaviour-invalid`` when ``frame`` sits on
a setpoint, on a channel a model wires, beside ``start`` or
``start_file``, or on a channel whose behaviour states no ``stream``, and when a
background file is no ``.npy`` file of the facility tree.

``gate`` says what a channel does while an interlock-like input blocks it.
``inputs`` maps each input's address to its **blocking label**; while any input
reads its blocking label the channel takes ``gated``, and otherwise it behaves
as its other behaviour keys say. ``gated`` is typed by the gated channel: a factor
greater than zero on a float channel (the value is scaled by it), a label on a
bool or enum channel, an integer on an int channel. In the preset, the
sum signal of the first beam position monitor in the gun-to-linac line drops
to 1% of full beam while the gun's heater or its high voltage is off:

.. code-block:: yaml

   GTL:DIAG:BPM:01:SUM:RB:
     start: 1.0
     gate:
       inputs:
         GTL:GUN:EGUN:01:HEATER_ON:RB: 'FALSE'
         GTL:GUN:EGUN:01:HV_ON:RB: 'FALSE'
       gated: 0.01

The build checks both keys and stops with ``value-invalid`` when:

- ``pulse`` sits on a channel that is not a waveform, or its ``driver`` is not
  an unwired float channel, or its ``enable`` is not an unwired bool channel;
- ``gate`` sits on a channel that is not float, int, bool or enum; an input is
  wired, is not a bool or enum channel, or names a label that channel does not
  have; or ``gated`` does not fit the channel's type as above;
- ``gate`` inputs form a cycle (``a`` gated by ``b`` gated by ``a``).

A ``pulse`` or ``gate`` input, a ``stream``'s ``enable``, a ``counts`` or a
channel of a ``frame`` that names no channel stops the build with
``reference-missing``.

``topoff`` makes a float channel a stored current under top-off: it starts
each ``period_s`` at ``ceiling`` and decays with the lifetime ``lifetime_h``
until the next refill. ``topoff_lifetime`` makes a channel read that lifetime,
named by the channel that carries the ``topoff`` behaviour, so current and lifetime
always agree.

.. code-block:: yaml

   SR:DIAG:DCCT:01:CURRENT:RB:
     topoff:
       ceiling: 500.0
       lifetime_h: 7.0
       period_s: 31.0
   SR:DIAG:DCCT:01:LIFETIME:RB:
     topoff_lifetime:
       of: SR:DIAG:DCCT:01:CURRENT:RB

The channel holds the sawtooth's mean, which is what its limits and the
archive's start state see. The build stops with ``value-invalid`` when
``topoff`` sits on a channel that is not float or ``lifetime_h`` or
``period_s`` is not above zero, and with ``behaviour-invalid`` when ``topoff`` has
a ``start`` beside it or ``topoff_lifetime.of`` names no channel with a
``topoff`` behaviour. Live reads and the archive show the same sawtooth.

``follows`` says whether the simulation copies a setpoint's writes into this
readback. By default it does when exactly one setpoint names the readback as
its ``pair`` and the two agree in ``value_type``, ``options`` and ``shape``,
and the readback states no ``idle``.
``follows: <setpoint>`` makes the copy where the default does not, and
``follows: none`` stops it where the default makes it. A followed readback
starts at its setpoint's value and takes each write at once, with its own noise
and drift on top.

A labelled readback (``bool`` or ``enum``) may follow a setpoint of another
type through ``follows: <setpoint>``, and then takes the state of the same
index. From a labelled setpoint of as many labels, ``Clear / Set`` into
``Off / On`` copies ``Set`` as ``On``. From a setpoint that holds a number,
``1`` (or ``1.0``) holds the readback's second label, and a fraction or a number
past its labels is refused and holds nothing. The default never copies by
index: only a behaviour asks for it.

The build stops with ``behaviour-invalid`` when ``follows`` sits on a channel no
setpoint names, on a readback several setpoints name, names a setpoint whose
``pair`` is another channel, or names a setpoint it cannot copy: one of another
type into an unlabelled readback, one with a different number of labels, or one
that holds neither labels nor a number. It stops when a number setpoint's start
value is no index of the readback's labels. It stops too when a followed
readback's behaviour gives it a value of its own (``topoff``, ``topoff_lifetime``,
``linear`` or ``pulse``): a write to the setpoint would replace that value, so
state ``follows: none`` on it. The simulator view's ``follows.json`` lists every
pair with whether the simulation follows it (``default``, ``behaviour`` or
``not followed``), why, and for a followed pair how it copies (``value`` or
``index``, with the label of each index), and counts each.

.. code-block:: yaml

   SR:VAC:VALVE:01:POSITION:OPEN:
     follows: none

``responds`` makes a status read the act of its command. After each write to
the command ``to``, the status reads ``value`` for ``for_s`` seconds, then its
``idle`` again; a second write while the act runs starts its time again.
``value`` may be left out on a status of two labels, where it is the label
that is not ``idle``; the build writes it into the facility file and marks it
filled by the build. The simulator in a container shows the return to ``idle``
up to one tick late; in process a read shows it at once. A ``gate`` still wins: a gated
status reads its gated value while an act runs.

.. code-block:: yaml

   ES1:MOT:STAGE:01:STATUS:MOVE:
     responds:
       to: ES1:MOT:STAGE:01:MOVE:SP
       for_s: 2.0
       value: MOVING

The build stops with ``behaviour-invalid`` when a model wires the status, the
status states no ``idle``, the behaviour states ``start`` or a value of its own
beside ``responds``, ``to`` names a further address or no command paired with
the status, or ``value`` is left out on a status without exactly two labels
or equals ``idle``. It stops with ``value-invalid`` when the status is a float
or waveform channel, ``for_s`` is not a finite number above zero, or ``value``
does not fit the channel's type. A ``to`` that names no channel stops the
build with ``reference-missing``.

``momentary`` makes a command fall back, as a push button does. A command
normally holds what was written to it; one that states ``momentary`` reads a
written value for ``for_s`` seconds, then its ``start`` again (the zero of
its type, or its first label, when the behaviour states none). A second write while
the time runs starts it again, and in a container the fall-back shows up to one
tick late, as for ``responds``. Only a client's write starts
the time: a value an active scenario sets is held. The command's readback
keeps the written value.

.. code-block:: yaml

   ES1:MOT:STAGE:01:STOP:SP:
     start: 'FALSE'
     momentary:
       for_s: 0.5

The build stops with ``behaviour-invalid`` when a model wires the channel, the
channel is no command, or the behaviour states ``responds`` or a value of its own
beside ``momentary``. It stops with ``value-invalid`` when the command is a
string or waveform channel or ``for_s`` is not a finite number above zero.

At run time the ``gate`` acts on the channel's held value, after a ``linear``
sum; ``drift`` and ``noise`` are added on top and ``clamp`` applied. A gated
float reads its value
times the factor, so it keeps a small residual that still moves; a gated bool
or enum reads the label ``gated``; a gated int reads the integer ``gated``.
Each input is read as its own current value, its own gate included, so gates
chain: an input that is itself gated blocks whenever its gate holds it at the
blocking label. An input the simulator does not serve never
blocks. Live reads, change notifications and the archive's generated history all
see the same gated value.

.. _facility-models-and-decks:

Models and decks
================

``simulation/models.yaml`` lists the simulation models. A model has a ``name``, the
``engine`` that runs it, the ``deck`` it runs over, the engine's ``settings``
and a ``wiring`` list. A model computes quantities, not addresses: the
strength of a magnet, the position at a monitor. So a wiring record is one
quantity of a device or place. It states what the quantity is in the model (an
``element`` of the deck and an ``engine`` block), the channels that set it
under ``inputs`` and the channels that read it under ``reads``:

.. code-block:: yaml

   - name: BTS
     engine: pyat
     deck: simulation/decks/BTS.json
     settings:
       pyat:
         solve: single_pass
         twiss_in:
           beta: [0.63, 9.6]
           alpha: [-0.32, 2.42]
           dispersion: [0.074, 0.018, 0.0, 0.0]
     wiring:
     - reads:
       - {address: BTS:DIAG:BPM:01:POSITION:X}
       element: BPM1
       engine:
         axis: x
       calibration:
         curve:
           linear: {gain: 0.001, offset: 0.0}
         energy_scaling: none

The ``pyat`` settings may also carry ``error_elements``, a list of
``{element: <name>, multipoles: true|false}`` naming deck elements no wiring
record names that a scenario may still misalign or give a multipole error; see
*Element errors* in :doc:`/architecture/virtual-accelerator`.

A setpoint and the readback of the same quantity are one record, the setpoint
under ``inputs`` and the readback under ``reads``:

.. code-block:: yaml

   - inputs:
     - {address: SR:MAG:QF:01:CURRENT:SP}
     reads:
     - {address: SR:MAG:QF:01:CURRENT:RB}
     element: QF01
     engine:
       attribute: PolynomB
       index: 1
     calibration:
       curve:
         linear: {gain: 0.006006155556990854, offset: 0.0}
       energy_scaling: brho

The record belongs to the device or place its channels are ``on``. Where
they are on different ones, the record states its own, as
``on: {device: <id>}`` or ``on: {place: <id>}``; the build stops with
``wiring-conflict`` on a wired channel that is on neither. The build gives
each record the id ``<model>/<device or place>/<quantity>``, here
``SR/SR/QF01/QF01.PolynomB[1]``. Its messages name a record by that id, and
so does a fix. One record of a model writes an element quantity: a second
record with ``inputs`` on the same element, or on a slice of it, whose
``engine`` block names the same quantity (here the same ``attribute`` and
``index``), stops the build with ``wiring-conflict`` on any device or place.
Setpoints that add into one quantity are the ``inputs`` of one record, and a
setpoint may be an input of several records. A held setting that names no
element is a quantity of its own. A
layer states a record once: a second one of the same id that is no second
writer stops the build with ``layer-duplicate``.

A record's ``calibration`` converts between the channels' hardware
value and the engine's physics value, as a ``linear`` gain and offset or a
``table``.

A record that drives several elements names them as ``slices`` in place of
``element``. Each slice states its ``element`` and may state two numbers,
which say different things:

- ``weight``: the share of the record's value the element takes, by design.
  ``1`` (the default) for an element that carries the whole value, ``0.5``
  for each half of a magnet the deck splits in two, a negative number for a
  magnet wound the other way.
- ``factor``: what this one magnet gives of its design at the same setpoint,
  a number above 0 and ``1`` by default. A magnet measured 0.3 % strong
  states ``1.003``.

A write puts the value times ``weight`` times ``factor`` on each element.
The setpoint starts at the design value, the first element's deck value over
its ``weight``, whatever the factors, and each simulated magnet starts at
that value through its own ``factor``; the response matrix is computed on
that machine. Two slices of a family, each stating its magnet's ``factor``:

.. code-block:: yaml

   - inputs:
     - {address: BR:MAG:DIPOLE-RAMP:01:CURRENT:SP}
     slices:
     - {element: BU1, device: BR/DIPOLE01, factor: 1.003}
     - {element: BU2, device: BR/DIPOLE02, factor: 0.998}

A channel under ``reads`` reads the value the record's inputs set, on the
record's way back. A read may state a ``calibration`` of its own and then
reads the same physics value through it: the record's ``curve`` gives the
physics value, and the read's ``inverse`` (or, with none, the inverse of its
``linear`` curve) gives the reading. So one quantity can be read in a second
unit. The voltage of the quadrupole's circuit, 0.1 V per ampere, is a channel
of its own:

.. code-block:: yaml

   - id: SR:MAG:QF:01:VOLTAGE:RB
     on: {device: SR/QF01}
     unit: V
     label: focusing quadrupole circuit voltage

and a second entry under the ``reads`` of the quadrupole's record, with the
strength a volt stands for as its curve:

.. code-block:: yaml

   - inputs:
     - {address: SR:MAG:QF:01:CURRENT:SP}
     reads:
     - {address: SR:MAG:QF:01:CURRENT:RB}
     - address: SR:MAG:QF:01:VOLTAGE:RB
       calibration:
         curve:
           linear: {gain: 0.06006155556990854, offset: 0.0}
         energy_scaling: brho
     element: QF01
     engine:
       attribute: PolynomB
       index: 1
     calibration:
       curve:
         linear: {gain: 0.006006155556990854, offset: 0.0}
       energy_scaling: brho

A read's ``curve`` runs the way every curve does, from its own unit to
the physics value; a ``table`` needs an ``inverse``. State the record's
``energy_scaling`` on it unless its unit does not move with the beam energy
as the setpoint's does. Its computed ``default`` is the value it is served
with at start, and its behaviour's noise and drift act in its own unit.

A record may be a property of the whole deck: one that names no
element and the engine ``attribute: energy`` is the deck's energy, set through
the curve from its unit to electron-volts. The deck is at its own energy while
the setpoint holds its ``default``, and moves from there as the curve's value
does. The current of a string of bending magnets and the string's voltage,
0.5 V per ampere, are two channels on the string's supply, a device of
``records/devices.yaml``:

.. code-block:: yaml

   - id: SR/BEND-PS
     class: PowerSupply
     place: SR

.. code-block:: yaml

   - id: SR:MAG:BEND:CURRENT:SP
     role: setpoint
     unit: A
     label: bending magnet string current
     on: {device: SR/BEND-PS}
   - id: SR:MAG:BEND:VOLTAGE:RB
     unit: V
     label: bending magnet string voltage
     on: {device: SR/BEND-PS}

and one record that names no element:

.. code-block:: yaml

   - inputs:
     - {address: SR:MAG:BEND:CURRENT:SP}
     reads:
     - address: SR:MAG:BEND:VOLTAGE:RB
       calibration:
         curve:
           linear: {gain: 8.0e+6, offset: 0.0}
         energy_scaling: none
     engine:
       attribute: energy
     calibration:
       curve:
         linear: {gain: 4.0e+6, offset: 0.0}
       energy_scaling: none

The voltage reads the value of the record's curve at the current the
setpoint holds, through its own way back: 250 V at 500 A here. Both curves end
in the same unit, the one the record's curve states, so write the read's
curve against the record's curve and not against the deck, whose energy may
differ from the curve's by a constant factor. Such a read states
``energy_scaling: none``, as the value of the record's curve does not move
with the beam rigidity; the build stops on any other with ``engine-invalid``.

The model computes a read from the inputs of its record, so it reads them
whether or not the channels ``pair`` the two and where its behaviour states
``follows: none``; its ``default`` is the value it is served with in each
case.

A quantity several setpoints add up to lists them all under ``inputs``, each
with the ``weight`` its value is taken with (``1`` by default; a number, or
the address of a setpoint whose value is the weight). The inputs state one
unit. Each written value is served as written, and a channel under ``reads``
reads the sum. Only the ``pyat`` engine sums: on ``injection``, ``ladder``,
``pyorbit`` and ``dt4acc`` a record takes one input of weight 1, and the build
stops with ``engine-invalid`` on any other.

A record's one input of weight 1 is its own setpoint: the channel the quantity
is written by name. A record of several inputs says which of them is, with
``setpoint``:

.. code-block:: yaml

   - setpoint: SR:MAG:QF:01:CURRENT:SP
     inputs:
     - {address: SR:MAG:QF:01:CURRENT:SP}
     - {address: SR:MAG:QF:01:TRIM:SP}
     - {address: SR:MAG:QF:FF:SP, weight: 0.1}
     element: QF01
     engine:
       attribute: PolynomB
       index: 1

The other inputs add to it. The build stops with ``pair-invalid`` when the key
is missing or does not name one of the record's inputs, one of weight 1, and with
``wiring-conflict`` when it names the setpoint of another record of the model.
A record of several inputs that has no setpoint of its own says so with
``setpoint: null``: it is set from its inputs alone and named by its ``id``,
as a strength a few supplies share is. A record of one input cannot state
null: its input is its setpoint.

Channels no simulated model wires are served by the behaviour model from
their behaviours. Which models a deployment serves, and what a failed one looks like, is
in :ref:`architecture-simulation-models`.

A value served under more than one address is still one channel entry. Each
further address is a channel of its own:

.. code-block:: yaml

   - id: BTS:RACK:03:UNIT:01:X
     label: BPM 01 horizontal position, as the rack unit names it

and the entry lists it under ``also``:

.. code-block:: yaml

   - reads:
     - {address: BTS:DIAG:BPM:01:POSITION:X, also: [BTS:RACK:03:UNIT:01:X]}
     element: BPM1
     engine:
       axis: x

Each address under ``also`` is a channel of ``records/channels.yaml`` that
states only its ``id``, its place (``on``, ``endpoint_of``), its names
(``names``, ``former_addresses``), its ``label`` and its ``description``.
Every other slot is that of the entry's ``address``, ``role`` and ``unit``
included: the build writes its ``role``, ``value_type``, ``options`` and
``shape`` on the further address, and stops when a source states any slot but
its own on it, naming the slot and the ``address``. It reads what ``address``
reads at the same instant, with the same calibration, motion and readout
noise, a write to it is a write to ``address``, it reads back the ``pair`` of
``address`` and settles within its ``tolerance``, and on a command it has the
time bound and the status of ``address``; a limit is still stated per address,
and the build stops when a setpoint's ``pair`` names an address under
``also``. A scenario block that
names channels by address (``overrides``, ``noise``, ``couple``,
``channel_faults``, ``still``, ``errors.channels``) may name either. An
address is read through one record: the build stops when two records name it
under ``reads`` or ``also``. A setpoint may be an input of several records of
its model.

Measurement
===========

``simulation/measurement/<model>.yaml`` states which measurements a model allows and
what they use. The demo preset ships this one for its storage
ring:

.. literalinclude:: ../../../src/osprey/templates/facilities/example/simulation/measurement/SR.yaml
   :language: yaml
   :caption: simulation/measurement/SR.yaml
   :start-after: Delete this line to make the file yours.

``kinds`` names the allowed measurements: ``orm``, ``dispersion``, ``trm``,
``crm`` and ``chromaticity_monitor``. ``groups`` names the group, or the list
of groups taken together, that plays each part (``bpm``, ``hcor``, ``vcor``,
``quad``, ``sext``) and
``instruments`` the channel each instrument is read or stepped on (``tune``,
``rf``). Each kind needs its own members and step keys, and the build stops
when the file allows a kind without them, names a member its model does
not wire, or names a ``tune`` reading of one plane that no single reading of
the other plane pairs with:

.. list-table::
   :header-rows: 1
   :widths: 25 40 35

   * - Kind
     - Groups and instruments
     - Keys
   * - ``orm``
     - ``bpm``, ``hcor``, ``vcor``
     - ``corrector_delta``
   * - ``dispersion``
     - ``bpm``, ``hcor``, ``vcor``, ``rf``
     - ``frequency_delta``
   * - ``trm``
     - ``quad``, ``tune``
     - ``quad_delta``
   * - ``crm``
     - ``sext``, ``tune``, ``rf``
     - ``sextu_delta``
   * - ``chromaticity_monitor``
     - ``tune``, ``rf``
     - ``n_step``, ``n_avg_meas``, ``fit_order``, ``sleep_between_step``,
       ``sleep_between_meas``

A measurement OSPREY does not ship is a kind an installed package registers
(:doc:`pyaml/register-a-measurement-kind`). It is listed under ``kinds`` like the
five, may name roles of its own under ``groups`` and ``instruments``, and
takes its own settings under ``kind_blocks.<kind>``.

A model solved in a single pass allows only the kinds that run single pass;
of the shipped ones, ``orm`` alone. A group plays one role;
only ``hcor`` and ``vcor`` may name the same group. A role naming several
groups is one pyAML array named after the role. A magnet role (``hcor``,
``vcor``, ``quad``, ``sext``) holds the setpoints of its devices that set a
magnet, those the model wires to a lattice element; a written input wired with
no element, such as an input a supply sums into its setpoint, is no member,
unless its channel names the magnet in ``endpoint_of``. A steerer on an element
the deck rolls is in the role of the plane that takes the larger part of its
kick; one that ends in no corrector role prints a ``steerer-left-out`` warning.
The build stops on a magnet
role naming a setpoint that supplies a device that is no corrector, quadrupole,
sextupole or
octupole, upright or skew (a device stating no class is a corrector when its
setpoint steers a plane), and on the ``bpm`` role naming a device that is no
BPM. The tools that run these measurements are in :doc:`pyaml/index`.

A magnet with several strengths, such as a sextupole with corrector and skew
quadrupole windings, is one device per strength, since a magnet is named and
typed by its device. The magnet itself is a device of class
``CombinedFunctionMagnet`` in ``records/devices.yaml``:

.. code-block:: yaml

   - id: SR/SH1
     class: CombinedFunctionMagnet
   - id: SR/SH1-S
     class: Sextupole
   - id: SR/SH1-H
     class: HCorrector

and each strength device states a ``part_of`` relation to it in
``records/relations.yaml``:

.. code-block:: yaml

   - id: SH1-S-part-of-SH1
     type: part_of
     subject: {device: SR/SH1-S}
     object: {device: SR/SH1}
   - id: SH1-H-part-of-SH1
     type: part_of
     subject: {device: SR/SH1-H}
     object: {device: SR/SH1}

Each strength device carries its own setpoint, and the model wires each to the
one lattice element, on its own engine quantity. pyAML sets one strength of
such a magnet by writing the channel of every strength, the others at the
strength they hold.

Some magnets have no setpoint per strength: a few supplies feed the windings
together, and each strength is a weighted sum of their currents. The supply
setpoints are then channels of the magnet device, and a strength device holds
no channel. Its wiring record names it with ``on: {device: SR/SH1-S}``, takes
the supplies as ``inputs``, each with its ``weight``, and converts their sum
by its ``calibration``. A measurement role holds such a strength by its
device, which is why ``pyaml_measure`` takes a corrector by its device id.
The pyAML view holds the magnet when all its strengths drive the one lattice
element that carries the magnet's name in the view (``SR_SH1``) and the
calibration of each is a strictly monotone ``table``; any other magnet is left
out of the view, with the reason in a build note.

pyAML sets one strength of such a magnet by writing every supply of the
magnet, with the smallest currents that give the magnet's strengths, so the
first step of a measurement moves supplies that hold another split of those
strengths. State a ``max_step`` for each supply (`Limits`_): the measurement
holds each supply to half of it, that move included, and refuses a supply
without one. The two calls such a measurement takes are in
:ref:`how-to-pyaml-shared-supplies`.

Scenarios
=========

Each file under ``simulation/scenarios/`` is one way the simulated facility departs from
the base scenario: value overrides, errors, channel faults, its own motion
(drivers, couplings, noise), archive history and logbook entries. The
simulator activates the scenarios the profile lists under
``simulation.default_scenarios`` when it first comes up. A scenario file that
states ``start`` or ``start_on`` stops the build. A deployment that runs the stand-in has two
simulator targets, and ``{va: [...], standin: [...]}`` gives each its own
list, so one target starts clean and the other with a set of errors.
Writing and applying them is in :ref:`how-to-run-scenarios`.

Knowledge
=========

``knowledge/`` is the facility knowledge bundle: the pages agents read about
subsystems, devices and procedures. A page links itself to a device with the
``device_id`` key of its frontmatter; the build names a page whose id is no
device of the facility and goes on. The bundle's format is in
:doc:`/how-to/facility-knowledge/okf-bundle`.

Build
=====

``osprey build`` runs the checks of ``osprey facility validate`` but the
response check, stops at the first that fails, and then writes
``build/facility.json`` and the views into the deployment's render and each
login and image render.

.. seealso::

   :doc:`/architecture/facility-file`
      The facility file, each view the build writes from it and what reads
      it.

   :ref:`cli-osprey-facility`
      Every exit and message of ``osprey facility validate``, ``show`` and
      the importers.

.. toctree::
   :hidden:

   import-mml-export
