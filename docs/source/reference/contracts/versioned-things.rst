.. _reference-versioned-things:

==========================
Everything OSPREY Versions
==========================

This page lists every number that says which version of something a file, a
package or a reader expects, and says how to change one. To bring a deployment
to a new release, see :ref:`Upgrade a deployment <upgrading-osprey>`.

Is my repository current?
=========================

.. code-block:: bash

   osprey upgrade --check

This compares your repository's **format stamp** with the OSPREY you have
installed and writes nothing. The stamp is the first two rows of
:ref:`the table <versioned-things-table>`:

- the **deployment** row, in ``.osprey/format``, for the profile and the rest
  of the deployment's own files;
- the **facility** row, in ``.osprey-format`` at the root of the facility tree,
  for the machine facts. It is not the version in the ``facility.json`` header.

Changing a number
=================

Change the number at its defining place and its mirrors, edit its row in
``docs/source/reference/contracts/versioned-things.yml``, and regenerate the
table. The test suite fails when any of them disagree.

.. code-block:: bash

   uv run python scripts/check_versioned_things.py write

Shipping a format change
------------------------

A change that breaks a deployment or a facility tree of the last release ships
with an **upgrade entry**, which some messages call a ledger entry. It is a new
folder in the directory that defines its stamp row, and it raises that row by
one.

A changed default or a changed meaning is a break too, and no check finds it:
the upgrade tests see only what stops an upgrade, a validation or a build.

1. Choose the kind:

   - **automatic** — the repository's files decide the new text. The upgrade
     writes it.
   - **guided** — the files do not decide it, and the next build or launch would
     stop. The upgrade stops until a person has made the change.
   - **notice** — there is nothing to edit in the repository, or its files do not
     show reliably that it is affected. The upgrade prints it and goes on.

   An automatic entry leaves out the cases it cannot decide, and a guided entry
   after it takes them.

2. Write the folder. The docstring of the ``osprey_facility.ledger`` module says
   what it holds. Its title says what changes for the facility, not what the step
   does; the release page shows it. ``refuse_from`` is the framework release the change ships in.

3. For an automatic or guided entry, put an old spelling into ``lay()`` in
   ``tests/upgrade/hand_edited_<YYYY>_<MM>.py``. For a guided one, also add the
   edit a person would make to ``ANSWERS`` there. ``ANSWERS`` follows the order
   of the stops: the deployment entries by number, then the facility entries.

4. Name the entry in the changelog fragment, as ``changelog.d/README.md`` says.

Then run the check and the upgrade tests:

.. code-block:: bash

   uv run python scripts/check.py run breaking-changes
   uv run --extra dev pytest tests/upgrade

A released entry is frozen
~~~~~~~~~~~~~~~~~~~~~~~~~~

Nothing in an entry's folder may change once a final release of its package
holds it: ``osprey-framework`` for the deployment row, ``osprey-facility`` for
the facility row. A correction is a new entry. Only ``refuse_from`` can still
move, and only to a later release, with a row in ``EXTENSIONS`` in
``scripts/check_upgrade_history.py``.

When the upgrade tests fail
~~~~~~~~~~~~~~~~~~~~~~~~~~~

``tests/upgrade/test_upgrade_from_<YYYY>_<MM>.py`` upgrades, validates and builds
archived deployments of the last final release, the **snapshots**:

- **"A deployment of the last final release no longer upgrades"** — add the
  missing entry, or accept the old form again. If the output is a crash, fix the
  crash.
- **"no answer for <entry>"** — a guided entry stopped the upgrade. Add its edit
  to ``ANSWERS``, or to ``UNEDITED`` in the test module when an unedited snapshot
  stops there.
- **"<entry> is still left"** — the entry's ``check.py`` still lists work after
  the edit. Correct the edit, the guide or the check.
- **A list of entries differs** — an entry found nothing to change in the
  hand-edited deployment, or ``ANSWERS`` is out of order. When the deployment
  cannot hold the old spelling, add the entry to ``APPLIED_ELSEWHERE``, or a guided
  one to ``STOPS_ELSEWHERE``, in the test module and test it on its own.
- **test_every_snapshot_is_upgraded** — the archives and ``UNEDITED`` differ. Add
  a missing archive to ``UNEDITED`` as ``<name>-<release>``, with the edits its
  stops ask for, or ``{}`` for none.

Never change a snapshot to make a test pass; a check refuses it.

``plugins/osprey/skills/release/SKILL.md`` says how to check the entries and the
snapshots before a release, and how to make new snapshots after it.

.. _versioned-things-table:

The table
=========

**Defined at** is the one place in the source that sets the value. For the two
stamp rows it is the folder of shipped entries, and the value is the highest
number in it. **Mirrors** are other places that repeat the value and must match
it.

.. include:: _versioned-things.rst.inc
