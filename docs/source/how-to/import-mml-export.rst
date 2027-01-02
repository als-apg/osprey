.. _how-to-import-mml-export:

===================================
Import a MATLAB Middle Layer export
===================================

``osprey facility import mml`` reads a MATLAB Middle Layer (MML) export and
writes it as sources of your facility description, under
``facility/imported/mml/``. ``osprey build`` merges those sources with
everything else under ``facility/``; the import itself builds nothing.

Export from MATLAB
==================

The exporter ships with OSPREY. Print it, copy it to the MATLAB host and run it
once per sub-machine:

.. code-block:: bash

   osprey facility import mml --print-exporter > mml_export.m

Each run writes six files that share a stem. The import is given the
``<stem>.ao.json`` and reads the other five from beside it.
``osprey facility import mml --help`` lists the six files and what a run needs
of the MML.

What the files contain
----------------------

The lattice is saved first, before the export samples anything. Reading a
nominal reaches its answer through the lattice's own closed orbit and turns
radiation off or the cavity on to get one, leaving the lattice in whichever
state it needed, so a lattice saved afterwards would no longer be the one the
rest of the export describes. A model measurement of the response matrix steps
its correctors on a copy, so what it leaves behind is what its own readings
needed rather than the columns it built.

Each file opens with an ``_export`` block recording the exporter version, the
MATLAB version, the machine, the sub-machine and when the export ran. After it
come the AO families (or the AD fields) as the MML holds them, with a
few values rewritten so JSON can carry them faithfully:

- function handles become ``{"$fn": "<name>", "file": "<path>"}``;
- padded char matrices become one trimmed string per row;
- ``Inf``, ``-Inf`` and ``NaN`` are written as the strings ``"Inf"``,
  ``"-Inf"`` and ``"NaN"``, never as ``null``, which would lose the value;
- logicals become ``0``/``1``, and the ``Handles`` field (plot handles) is left
  out.

Everything else is written as is. The script only reads from the MML;
it sets nothing on the machine.

``va.json`` is the part the MML cannot state as stored data. It opens
with a fingerprint of the lattice the file belongs to: element count, a digest
of the family names in lattice order, the model energy, and where any parameter
element sits. The importer recomputes it from the lattice file: a lattice that
disagrees on the elements is refused, and an energy that differs alone is
reported. Then one block per family: the Setpoint's and the Monitor's own
hardware-to-physics calibrations, and the Monitor's physics-to-hardware
inverse, each sampled through the facility's own conversion functions rather
than read out of their stored parameters; whether the Setpoint's conversion
carries the beam's rigidity; the per-device nominal the MML's model
read gives; what the family's own readings are corrected by, where it states
it; and, for a family the beam energy is read from, the energy table its
current maps to. The exporter's own header lists every key.

The corrections (a gain, an offset, a roll and a crunch, one number per device)
belong to whichever family states them, not to the beam monitors alone. A
facility that calibrates its magnets and correctors from an orbit measurement
keeps their gains and rolls under the same four names, so an export of a whole
lattice usually carries a block of them on a dozen or more families. They are
four numbers per device and nothing is resampled for them, so what that costs
the file is negligible. The offset is in the family's own **hardware** units
(what its readback answers in, millimetres on most beam monitors) and not the
physics units of the conversion beside it. A number the facility states nowhere
is left out rather than defaulted, and one written in a shape that is not one
per device is refused by name and costs that family only that number.

The numbers are looked up in the three places the MML looks: the
family's ``Monitor`` field, the family itself, then the facility's physics data
file, which a facility fills from an orbit fit and copies into the Accelerator
Objects at operating-mode set-up. Run the export from a session where that
set-up has run. An answer that came from the physics data can hold ``"NaN"``
for single devices, because that file is stored against its own device list
and a device it does not cover comes back as no number, named on the console as
it happens. Such an entry means the facility states nothing for that one
device.

A family whose conversions refuse a sample keeps the facts already in hand and
records the MATLAB message under ``refused``; it costs the export nothing else.
The same holds for the response matrix. A file the Accelerator Data names but
the MML cannot find ends in its own measurement of the model, and so
does an Accelerator Data that names no file at all: naming nothing is the one
state the MML answers with a file-chooser dialog, and an export runs
unattended, so the measurement is asked for directly instead. Each block's
``origin`` says whether the matrix was measured on the machine or computed from
a model, which is not the same question as whether a file answered, since a
facility may keep a computed matrix in a file like any other. A matrix computed
from a model says nothing about the machine: ``osprey facility validate`` then
compares a deck against a deck. The MML's model holds every magnet at its
design, so such a matrix is held against the model as designed, every slice
``factor`` taken as 1; a measured matrix is held against the model as wired,
each magnet's ``factor`` included (see :doc:`/how-to/describe-your-facility`).

The ``<stem>.model.json`` file is not imported: it is what a check of OSPREY's
model against the MML's reads.

Run the import
==============

.. code-block:: bash

   osprey facility import mml mymachine.storagering.ao.json mymachine.booster.ao.json

The first run finds no mapping, writes a draft to
``facility/imported/mml/mapping.yaml`` and stops with
``import mml: mapping-draft``. No record is written. Review the draft, then
run the same command again.

The import takes every export the mapping names: a run given a subset is
refused by the mapping check, which names each system no given export carries.

Each deck is held to the lattice its export was sampled over. A
``<stem>.lattice.mat`` with another element count, other family names or other
parameter elements than the export states stops the import with
``import mml: export-invalid`` and names the fact that differs: import the
lattice the export was sampled from, or export again over this one. An energy
that differs alone is reported and the import goes on.

Review the mapping
==================

The mapping holds every decision the export does not state. The draft fills in
what the export does say and leaves ``null`` in each slot only you can decide.
Every ``null`` must be replaced: the import stops with
``import mml: mapping-undecided`` while one remains.

``families.<raw>.devices`` says which device each slot of a family is. It takes
one of five forms:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Value
     - Meaning
   * - ``names``
     - The export's ``CommonNames``, by position. This is the default when the
       key is absent.
   * - ``address``
     - The device segment of each slot's address.
   * - a list of local names
     - One name per device, in the family's order.
   * - ``{coordinates: <stem>}``
     - One device per ``DeviceList`` row, ``<stem>_<sector>_<device>``.
       Families that list the same devices use the same stem.
   * - ``{same_as: <family>}``
     - The named family's devices: matched by ``[sector, device]`` where both
       families state a DeviceList, so the named family may carry more; slot by
       slot otherwise.

This fragment of ``mapping.yaml`` shows one ``devices`` answer per family; the
family's other keys (``aliases``, ``description``, ``provenance``,
``channels`` and ``fields``, all required) stay as drafted:

.. code-block:: yaml

   families:
     HCM:
       devices: names
     VCM:
       devices: {same_as: HCM}
     BPMx:
       devices: {coordinates: BPM}
     BPMy:
       devices: {same_as: BPMx}
     IonGauge:
       devices: address
     RF:
       devices: [cavity1, cavity2]

The import stops with ``import mml: mapping-invalid`` for a list of the wrong
length, for ``names`` on a family the export leaves nameless, for
``coordinates`` on a family with no DeviceList, for a ``same_as`` target that is
itself a ``same_as``, and for a ``[sector, device]`` the ``same_as`` target
lacks.

**Families that share addresses.** One physical device listed under several
families must resolve to one id. The draft proposes this, giving the largest
family ``{coordinates: <stem>}`` and the others ``{same_as: <it>}``, and says
so in a comment under each answer. An import under which a wired channel would
be two devices stops with ``import mml: mapping-invalid``, naming the channel,
both families, both ids and the fix.

``models.<name>.wiring`` lists the families the model drives or reads, each
with the field, engine attribute and calibration that bind it to the deck.
The optional ``models.<name>.tune`` names the channels the model's tunes are
read on: one address per plane, ``{x: <address>, y: <address>}`` and
optionally ``s``, or one waveform, ``{address: <address>, planes: [x, y]}``,
its planes optionally ending in ``s``.

The optional top-level ``branches:`` block declares classes the shared
vocabulary lacks, each as ``<class>: {parent, description}``. A family whose
``class`` is neither a vocabulary class nor a declared branch names the class
it extends as its ``branch``. The import writes each class the vocabulary
lacks to ``vocabulary/classes.yaml``.

The ``facility:`` block seeds ``facility/identity.yaml`` on the first
import and is then removed from the mapping.

A mapping that disagrees with the exports prints one ``<key>: <message>`` line
per problem and writes nothing. Fix each line and run the import again.

What the import writes
======================

A clean run prints one ``wrote <path>`` line per file. The record files under
``facility/imported/mml/`` are rewritten by every import; ``mapping.yaml``
is yours and is only drafted when absent. The authored files beside them ---
``limits.yaml``, ``simulation/behaviours.yaml``, ``identity.yaml``,
``simulation/measurement/<model>.yaml`` and ``simulation/scenarios/readout.yaml`` --- are created
only when absent and never rewritten, so your edits to them survive a
re-import. Beside an existing ``limits.yaml`` the import prints a
``limits differ: <address>: file <what it states>; export <what it states>``
line for each record whose band the export states otherwise, each side worded
as the validate report words a record (for example ``min_value 0.0, no
max_value``), and one ``limits not recorded:`` line counting the setpoints the
export bands that the file has no record for, followed by the first ten, each
as ``<address>: <what the export states>`` in the same words; it writes none
of them. A
``Range`` given as one row per device whose row count is not the family's
device count gives no band, and the import prints one ``limits table
skipped:`` line for that field. ``vocabulary/classes.yaml`` is created when absent; when it exists, the import
appends only the classes it lacks and leaves its rows as written.
``simulation/measurement/<model>.yaml`` names, as ``quad`` and ``sext``, the families the
export tags as tune and chromaticity correctors, and lists every kind those
groups and instruments allow; the import names the wired families it left out.

Each device carries the export's ``CommonNames`` entry as its ``label``. The
import writes one group per physical family: families that list the same
devices (``BPMx`` and ``BPMy``) are one group named by their common stem and
described by the family sentences. Each channel is described as
``<device>: <field sentence>``, from the mapping.

Each channel carries the role of its field's direction and the signal the
mapping gives the field. The import writes no ``pair``: ``osprey build`` pairs
each setpoint with the one readback on the same device whose signal names the
same quantity, so a field without a signal stays unpaired. A family whose
devices hold one coil per plane maps its current fields to the plane-qualified
signals (``current_x_setpoint``, ``current_x_readback``, ``current_y_setpoint``,
``current_y_readback``), so the build pairs each coil with its own readback.

One family entry serves every model that carries the family, but a field can
carry a current in one model and another quantity in the next. A field's
``by_model`` answers its signal for those models, keyed by the model's system
token as under ``models``; ``null`` gives that model's channels no signal:

.. code-block:: yaml

   families:
     QF:
       fields:
         Setpoint:
           description: Power-supply current setpoint per magnet.
           provenance: stated
           signal: current_setpoint
           by_model:
             TL: normalized_strength_setpoint   # this model states it in 1/m^2

The draft reads each model's units on its own. A magnet field stated in a
current gives the current signals. A multipole's field stated in a normalized
strength (``1/m^2``, ``m^-3``) gives ``normalized_strength_setpoint`` and
``normalized_strength_readback``. A corrector's field stated in an angle
(``rad``, ``mrad``) gives ``kick_angle_setpoint`` and ``kick_angle_readback``.
A setpoint is drafted only for the family's one written field of that quantity.
The ``signal`` is the one most models give, and ``by_model`` lists only the models that differ. The mapping
check, and with it the import, stops when a field gives a current signal to a
model whose units for the field are not a current, and names the ``by_model``
answer to add. Any answer for the model settles it, even one that keeps the
current where the export's units are out of date.
Each device carries the export's ``Position`` as ``s`` with its ``model``, and
the build stops (``place-conflict``) when a wired device's deck disagrees.

``imported/mml/rows.json`` records which device each export ``DeviceList`` row
became, and the response check reads it.

Places from ``DeviceList``
--------------------------

The import writes places only for a model whose mapping entry answers
``places``; a mapping with no such answer writes no ``places.yaml`` and no
device ``place``. The model is a place, and each sector ``sectors`` lists is a
place under it, named by ``token`` formatted with the sector number. This
fragment of ``mapping.yaml`` shows only the ``places`` answer; the model's
``description`` and ``provenance`` are required and stay as drafted:

.. code-block:: yaml

   models:
     SR:
       name: SR
       places:
         sectors: {count: 12, token: "SR{sector:02d}"}   # SR/SR01 ... SR/SR12
         model_wide: [RF, TUNE, DCCT]                    # these sit on SR
         sector_override: {ExtractionKicker: 2}          # this sits in SR/SR02

The sector list is stated, never read off the rows, so a place exists whether
or not a device sits there. Each device of the model takes the first of: its
family is in ``model_wide`` (the model); its family has a ``sector_override``
(that sector); its ``DeviceList`` rows name several sectors (the model); its
rows name one sector (that sector); it has no row (the model). Both answers
are this model's, so a family shared by two models can be sectored on one and
model-wide on the other. A device's address is never where its place comes
from: a series supply's one address feeds many magnets, each placed by its own
row.

Two placements stop the import before anything is written: a row naming a
sector beyond the list, and a device placed by its row and bound alone to an
address that begins with another sector's token. Answer either with
``sector_override`` or ``model_wide``. The build records these places as
``place_from: imported``. A span that is the device's sector or lies inside
it takes precedence, a span of the model above the sectors leaves the sector
standing, and a span of another sector stops the build ``place-conflict``.

A setpoint takes its ``tolerance`` from its write field's
``Setpoint.Tolerance``, one number per device or one for the family, written
``{absolute: <x>}`` in the field's ``HWUnits``. A setpoint gets none when the
field states no unit, or its tolerance is not a finite number above ``1e-12``
(an ``Inf``, or a machine-epsilon placeholder), and the import prints one line
counting the setpoint devices that export no usable ``Setpoint.Tolerance``.
A later importer that reads EPICS records instead takes the default from the
record: ``MDEL`` when it is above 0, else ``10^-PREC``, and never ``HOPR`` or
``LOPR``.

Two more lines count what the wiring pass derived, one per family and only when
the count is not zero:
``import mml: curves trimmed: <model>: family <family> (<n>)`` names a family
whose conversion curves the pass cut, and
``import mml: supplies folded: <model>: family <family> (<n>)`` names a family
whose supplies feed several devices. Both go to stdout and never stop the
import.

Before it reads an export, the import looks at ``facility/``:

* Hand-written records of a kind this format writes refuse the import, which
  names each file, changes nothing and exits 1. The mml format writes channel,
  device, group, model, deck, behaviour, limit, identity and measurement records; the
  list format writes channel and device records. A file is hand-written once its
  first line is neither its bundled-origin line nor the seed header the import
  writes atop the files it creates,
  ``# Seeded once by the facility import; edit this file by hand.``
  Corrections belong in ``provenance/fixes.yaml``.
* Once the facility holds an imported layer, records written by hand beside it
  stay and stop no import. They are the facility's own additions, such as a
  model no export states, and the build combines them with the layers.
* Bundled files are replaced, and one line says so:
  ``import mml: replaced the bundled example facility (<n> files)``. The line
  prints before the export is read, so a stop that follows it, such as a mapping
  draft, comes after the replacement.
* Everything else of your own stays, such as ``provenance/fixes.yaml``, your knowledge pages
  and hand-written records of other kinds.

The import regenerates the knowledge indexes, so your kept pages are listed, and
leaves a blank ``knowledge/index.md`` when no page remains.

The build derives the simulator's probe channel from the imported file. A stated
``simulation.default_scenarios`` naming a scenario the imported file lacks stops
the next build with the file's scenarios.

Check the result
================

.. code-block:: bash

   osprey facility validate

``validate`` runs every check ``osprey build`` makes. For each model whose
export carried a response matrix it also compares that matrix with the one the
imported model computes, and prints one ``response check <model>: …`` line. A
failing check exits 1. A corrector is judged on the monitors of the plane it
steers, which on an element the deck rolls is not the element's own axis; one
rolled halfway is judged on both. A corrector the export states a sizable
response of and no block judges fails the check
(``correctors not judged <n>: <setpoint>, …``), and so does an export whose
blocks are all unjudged (``judged blocks 0``). An export the exporter refused,
as for a machine with no stored response, is not checked and fails nothing; its
line gives the exporter's reason:

``response check <model>: not checked, the export was refused: <reason>``

A corrector whose exported signs mostly disagree with the model's is set aside
as reversed and not counted in its block. One line per model says how many
there are and names the first three of each block. Look at each one: either the
wiring and the export state opposite polarities, or the deck wrongly rolls the
corrector by about half a turn.

``response check <model>: reversed columns set aside <n> (<monitor family>/<corrector family> <n>: <setpoint>, …)``

When the check left rows out of the comparison, a further line for that model
gives the number of rows left out and the count per reason (unwired, no width,
unsolved, table calibration). Neither line changes the verdict or the exit
code, and both go to stderr:

``response check <model>: left out <n> rows (<k> unwired, <j> no width, <u> unsolved, <t> table calibration)``

The check converts a monitor reading to position with one slope, taken at the
centred beam. That is exact for a straight-line (gain and offset) calibration;
a table-calibrated monitor is left out of the check and counted on the
left-out line. If you need a more elaborate BPM calibration in the check, open
an issue.

.. seealso::

   G. Portmann, J. Corbett and A. Terebilo, "An Accelerator Control Middle
   Layer Using MATLAB", *Proc. PAC 2005*, Knoxville, pp. 4009--4011 ·
   `doi:10.1109/PAC.2005.1591699 <https://doi.org/10.1109/PAC.2005.1591699>`_.

   :doc:`/how-to/describe-your-facility`
      The facility description the import writes into.

   :doc:`/how-to/pyaml/index`
      The Python Accelerator Middle Layer, which measures on the imported
      models.

   :ref:`cli-osprey-facility`
      Every exit and message of ``osprey facility validate`` and
      ``osprey facility import mml``.
