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
is behind on, and writes nothing. What each state means and what to do about
it is in the ``osprey upgrade`` section of :doc:`/reference/cli`.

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
