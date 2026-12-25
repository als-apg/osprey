.. _reference-versioned-things:

==========================
Everything OSPREY Versions
==========================

OSPREY keeps many numbers that say which version of something a file, a
package or a reader expects: the format a deployment's files are written in,
the header of ``facility.json``, the contract an application declares. This
page lists every one of them in one table, so you can look up what a number
means, where it is set, what reads it and what happens when the two disagree.

Is my repository current?
=========================

Two of the numbers are written into your repository, and they are the ones an
upgrade can change for you. Together they form the **format stamp**:

- the **deployment** row, in ``.osprey/format``, covers the profile and the
  rest of the deployment's own files;
- the **facility** row, in ``.osprey-format`` at the root of the facility
  tree, covers the machine facts. It sits with the facility tree, so every
  deployment that mounts the same machine repository reads the same number.

A missing stamp, or a missing row in it, reads as format 1. The stamp is not a
facility source: it never changes ``facility.json``.

``.osprey/format`` also records ``osprey_release``, the OSPREY release the
deployment's CI installs. It is not a row and not a format number. A released
OSPREY writes it: ``osprey init`` when it creates the repository, and
``osprey upgrade`` each time it leaves the deployment row current. The pipeline
``osprey scaffold ci`` writes reads it. Commit ``.osprey/format``; CI installs a
new release only once the file that records it is committed.

To see where your repository stands against the OSPREY you have installed, run:

.. code-block:: bash

   osprey upgrade --check

It shows each row as current, older or newer, lists the changes an older row
is behind on, and writes nothing. ``osprey upgrade`` then takes those changes
one at a time. A change may rewrite, delete or move files; a file or a whole
directory it moved is reported as ``old → new``. A move never replaces something
already at the new path and never reaches into another git repository; what is
left where it was is listed for you to place. What each state means and what to
do about it is in the ``osprey upgrade`` section of :doc:`/reference/cli`.

The facility row is its own number, not the version in the ``facility.json``
header. The header is the contract with the readers of ``facility.json`` and
changes only when those readers must change; the facility row changes only
when facility sources written by hand must be rewritten. Both are in the
table below, and ``osprey upgrade --check`` shows both.

The table
=========

Each row is one named number, set in exactly one place:

- **Name** — the row's name.
- **Value** — the number this release ships.
- **Written by** — who or what writes it into a file.
- **Defined at** — the one place in the source that sets it. For the two
  stamp rows this is the folder of shipped changes: the current format is the
  highest change in it.
- **Read by** — what compares a value against it.
- **On mismatch** — what a user sees when the two disagree.
- **Mirrors** — other places that repeat the number and must match it.

.. include:: _versioned-things.rst.inc

Changing a number
=================

The table is generated from ``docs/source/reference/contracts/versioned-things.yml``
in the OSPREY repository; edit the row there, never the table. Continuous
integration runs ``scripts/check_versioned_things.py check``, which fails when
a row's value differs from its defining place, when a mirror has not been
updated with it, when an assignment to one of these numbers appears somewhere
the row does not list, or when this table is out of date.
``scripts/check_versioned_things.py write`` regenerates the table.

Shipping a format change
------------------------

One of the two stamp rows rises by one when a release adds a folder
``<format>-<slug>/`` to that row's directory. This folder is an **upgrade
entry**; some messages call it a ledger entry. Its ``entry.yml`` says what
changed, from which release an unchanged repository is refused
(``refuse_from``), and whether the change is automatic, guided or a notice.

An automatic change is a function ``plan(root)`` in ``step.py``. It writes
nothing itself: it returns one mapping from paths, relative to the row's root,
to what happens there, and OSPREY checks the plan and applies it. If any part
fails, it puts the files back and names each one it could not.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Value
     - Meaning
   * - bytes
     - Write this content to the path.
   * - ``None``
     - Delete the file at the path.
   * - a string
     - Move what is at this path, a file or a whole directory, to the key.

.. code-block:: python

   def plan(root):
       return {
           "simulation/behaviours.yaml": "simulation/seeds.yaml",  # new path: old path
       }

An empty mapping means there is nothing to do. Moves run first, so a file that
moves and changes is written at its new path. A plan is refused whole when it
moves onto something that exists, moves something that does not, or names a path
outside the root, behind a linked directory or in another git repository. Leave
such a case out of the plan and name it in a guided change that follows.
The full rules, and the files a guided change needs, are in the
``osprey_facility.ledger`` module.

Name the entry in the changelog
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A changelog fragment that starts with ``**Breaking change:**`` ends with one
line that names every entry for the break, the guided one beside the automatic
one, for example
``Upgrade entry: deployment/040-response-delay, deployment/041-response-delay-by-hand``.
When no repository has anything to change, the line gives the reason instead,
as in ``Upgrade entry: none (Python API only)``. ``changelog.d/README.md`` lists
the reasons it may give. ``uv run python scripts/check.py run breaking-changes``
finds a breaking change without the line and a new entry that no breaking
change names.

A released entry is frozen
~~~~~~~~~~~~~~~~~~~~~~~~~~

Nothing in an entry's folder may change once a final release of its package
holds it, ``osprey-framework`` for the deployment row and ``osprey-facility``
for the facility row. Some repositories have taken the change by then and never
run it again, so a correction is a new entry. A beta freezes nothing.

Only ``refuse_from`` can still move, and only to a later release. Change it in
``entry.yml`` and add the entry, the new date and the reason to ``EXTENSIONS``
in ``scripts/check_upgrade_history.py``.

When the upgrade tests fail
~~~~~~~~~~~~~~~~~~~~~~~~~~~

``tests/upgrade/test_upgrade_from_<YYYY>_<MM>.py`` takes archived deployments of
the last final release, the **snapshots**, through ``osprey upgrade``,
``osprey validate`` and ``osprey build``. What a failure says decides what to do:

- **"A deployment of the last final release no longer upgrades"** — OSPREY no
  longer accepts something that release wrote, and no entry changes it. The
  output below the message names it. Add the entry, or accept the old form
  again. If the output is a crash instead, fix the crash.
- **"no answer for <entry>"** — a new guided entry stopped the upgrade. Add the
  edit a person would make to ``ANSWERS`` in
  ``tests/upgrade/hand_edited_<YYYY>_<MM>.py``, or to ``UNEDITED`` in the test
  module when a snapshot nobody edited stops there.
- **"<entry> is still left"** — the edit was made and the entry's ``check.py``
  still lists work. Correct the edit, the guide or the check.
- **A list of entries differs** — each new entry must find something to change
  in the hand-edited deployment. Add an old spelling for it to ``lay()`` in
  ``hand_edited_<YYYY>_<MM>.py``.

Never change a snapshot to make a test pass; a check refuses it. New ones are
made after each final release, once it is on PyPI:

.. code-block:: bash

   uv run python scripts/make_upgrade_snapshot.py presets 2026.12.0

This writes an archive and a ``.sha256`` file for each preset to
``tests/upgrade/fixtures/from_2026_12/``. Commit both and add the archive's name
to ``UNEDITED``. The first release of a month also moves the tests to the new
folder; "Move the upgrade tests to the new release" in
``plugins/osprey/skills/release/SKILL.md`` has the steps.

Before a release
~~~~~~~~~~~~~~~~

Check that the entries and the snapshots fit the release before you tag it. The
release workflows run the same check on the tag:

.. code-block:: bash

   uv run python scripts/check_upgrade_release.py --tag v2026.12.0

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - The check says
     - What to do
   * - an entry "would first ship in" another release
     - Write the date from the message into its ``entry.yml``.
   * - code "still accepts" what an entry refuses
     - Make the code refuse the old spelling and remove it from
       ``ALLOWED_NAMES`` in ``scripts/check_retired_names.py``. To accept it
       longer, move the entry's ``refuse_from`` to a later release.
   * - a snapshot folder "holds no" file
     - Make the missing snapshots with the command it prints.
   * - the upgrade tests fail "when it judges as" the release
     - Repeat the run with the command it prints and treat it as any failure of
       the upgrade tests.
   * - ``next-framework`` is missing or already released (``osprey-facility``
       tags only)
     - Set it in ``packages/osprey-facility/pyproject.toml`` to the framework
       release that comes next.
   * - an entry breaks a rule of the format
     - Correct the entry folder the message names.
   * - the tag "cannot be judged"
     - This is not a pass. Do what the message says, such as fetching the tags
       and the full history, and run the check again.
