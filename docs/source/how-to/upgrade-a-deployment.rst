.. _upgrading-osprey:
.. _profile-root-migration:

Upgrade a Deployment
====================

A new OSPREY release can change where a deployment repository keeps its files
and how they are written. ``osprey upgrade`` brings the repository to the
release you installed. It makes the changes it can decide and gives you a guide
for each one that is yours to make. Until it is finished, ``osprey validate``,
``osprey build`` and ``osprey up`` refuse the repository; ``osprey down`` still
stops a running stack.

Only the upgrade from the previous feature release is guaranteed.
:doc:`What changes in this release </how-to/upgrading-to-this-release>` lists every step
and what behaves differently afterwards.

The steps
=========

Commit your own work first, and run everything at the root of the repository.

#. **Install the release.** :doc:`/getting-started/installation` covers
   pre-releases and source checkouts.

   .. code-block:: bash

      uv tool upgrade osprey-framework

#. **Check.** This lists the steps ahead and writes nothing.

   .. code-block:: bash

      osprey upgrade --check

#. **Upgrade.** Read the notes and notices it prints: some name something to
   change on each host. A notice is printed only once.

   .. code-block:: bash

      osprey upgrade

#. **Do the guided steps.** When the output has a part headed "Left for you",
   follow the guide in it and run ``osprey upgrade`` again. It stops at one
   guided step at a time, so repeat this until nothing is left for you.

#. **Take the changes to the presets.** Staging the upgrade first keeps it apart
   from :ref:`what this command changes <cli-osprey-init-revalidate>`:
   ``git diff`` then shows the changed files alone, and ``git status`` the new ones.

   .. code-block:: bash

      git add -A
      osprey init --revalidate

   Undo any change you do not want, and make by hand those you want from its
   "left for you" lists. A change you undo or leave is not offered again.

#. **Validate and build.** Fix what they report.

   .. code-block:: bash

      osprey validate
      osprey build

#. **Commit.** This also moves a pipeline written by ``osprey scaffold ci`` to
   the new release, which it reads from ``.osprey/format``.

   .. code-block:: bash

      git add -A
      git commit -m "Upgrade OSPREY"

``osprey up -d`` then starts the new build. To see how a scenario of yours
behaves now, apply it with ``osprey sim apply <name> --no-seed``. Without
``--no-seed``, the command can delete
:doc:`your logbook entries and the recorded archive </how-to/control-systems/use-virtual-accelerator>`.

Several hosts
=============

Upgrade the repository once, in one checkout. ``osprey upgrade`` finds nothing
left to do in the others.

#. Install the release on every host that deploys the repository before the
   commit reaches it. An older OSPREY cannot read an upgraded repository.
#. On each host, pull the commit. Then do what a note or notice asks for on each
   host, and repeat any change a guide had you make in ``.env``, which is not in
   git.
#. On each host, run ``osprey build`` and ``osprey up -d``. The build reads
   :ref:`the overlay that host selects <profile-host-variants>`, so it can report
   something the first host did not.

A shared machine repository
===========================

A machine repository that several deployments mount is upgraded on its own, in
:ref:`an order that keeps them all working <machine-repository-upgrade>`.
