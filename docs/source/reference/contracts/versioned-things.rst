.. _reference-versioned-things:

==========================
Everything OSPREY Versions
==========================

This page lists every number that says which version of something a file, a
package or a reader expects: where it is set, what reads it and what happens
when the two disagree.

Is my repository current?
=========================

.. code-block:: bash

   osprey upgrade --check

This compares your repository's **format stamp** with the OSPREY you have
installed and writes nothing. The stamp is the first two rows of the table:

- the **deployment** row, in ``.osprey/format``, for the profile and the rest
  of the deployment's own files;
- the **facility** row, in ``.osprey-format`` at the root of the facility tree,
  for the machine facts. Every deployment that mounts the same machine
  repository reads the same number. It is not the version in the
  ``facility.json`` header, which the readers of that file check.

What each state means, and what ``osprey upgrade`` changes, is in the
``osprey upgrade`` section of :doc:`/reference/cli`.

``.osprey/format`` also records ``osprey_release``, the release the deployment's
CI installs. A released OSPREY writes it when ``osprey init`` creates the
repository and when ``osprey upgrade`` leaves the deployment row current. Commit
the file, or CI does not see the new release.

The table
=========

**Defined at** is the one place in the source that sets the value. For the two
stamp rows it is the folder of shipped changes, and the value is the highest
change in it. **Mirrors** are other places that repeat the value and must match
it.

.. include:: _versioned-things.rst.inc

Changing a number
=================

Change the number at its defining place and its mirrors, edit its row in
``docs/source/reference/contracts/versioned-things.yml``, and run
``uv run python scripts/check_versioned_things.py write`` to regenerate the
table. The test suite runs the same script's ``check``, which fails when any of
them disagree.

Shipping a format change
------------------------

A release raises a stamp row by one with a new folder ``<format>-<slug>/`` in
that row's directory. This folder is an **upgrade entry**; some messages call it
a ledger entry. Its ``entry.yml`` says what changed, from which release an
unchanged repository is refused (``refuse_from``), and whether the change is
automatic, guided or a notice.

An automatic change is a function ``plan(root)`` in ``step.py``. It writes
nothing itself: it returns a mapping from each path, relative to the row's root,
to the bytes to write there, ``None`` to delete the file, or the old path to
move from. A plan OSPREY cannot apply safely, such as a move onto something that
exists, is refused whole. Leave such a case out of the plan and name it in a
guided change that follows.

The docstring of the ``osprey_facility.ledger`` module has the full rules and
the files each kind of entry needs.

Name the entry in the changelog
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A fragment that starts with ``**Breaking change:**`` ends with an
``Upgrade entry:`` line that names every entry for the break, or the reason there
is none. ``changelog.d/README.md`` has the form and the reasons.
``uv run python scripts/check.py run breaking-changes`` checks it.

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

- **"A deployment of the last final release no longer upgrades"** — OSPREY
  refuses something that release wrote, and no entry changes it. Add the entry,
  or accept the old form again. If the output is a crash, fix the crash.
- **"no answer for <entry>"** — a new guided entry stopped the upgrade. Add the
  edit a person would make to ``ANSWERS`` in
  ``tests/upgrade/hand_edited_<YYYY>_<MM>.py``, or to ``UNEDITED`` in the test
  module when an unedited snapshot stops there.
- **"<entry> is still left"** — the edit was made and the entry's ``check.py``
  still lists work. Correct the edit, the guide or the check.
- **A list of entries differs** — a new automatic or guided entry found nothing
  to change in the hand-edited deployment. Add an old spelling for it to
  ``lay()`` in ``hand_edited_<YYYY>_<MM>.py``.

Never change a snapshot to make a test pass; a check refuses it.

Before a release
~~~~~~~~~~~~~~~~

Check that the entries and the snapshots fit the release before you tag it. The
release workflows run the same check on the tag:

.. code-block:: bash

   uv run --extra dev python scripts/check_upgrade_release.py --tag v2026.12.0

Each problem it prints names the file to change. Exit code 2 means it could not
judge, which is not a pass. ``plugins/osprey/skills/release/SKILL.md`` has the
fixes, and the steps for making new snapshots after each final release.
